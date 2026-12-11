"""The constraint engine: compiled grammars, per-request matchers, masking.

Three objects mirror what a serving engine keeps around:

``GrammarCompiler``
    Owns an LRU cache keyed by the canonical schema text.  Compiling a
    grammar means walking the schema *and* binding it to the model's
    vocabulary (building the token trie and warming the per-state mask
    cache).  Requests that use the same schema share the compiled object.

``CompiledGrammar``
    Immutable w.r.t. requests.  Holds the vocabulary trie and a cache
    ``state -> allowed token ids``.  Mask computation walks the trie and
    feeds characters into the matcher state, pruning whole subtrees as soon
    as a character is rejected.  The cache is shared across requests, so a
    second request that reaches a grammar state the first one already
    visited pays nothing for the mask.

``Matcher``
    Per-request.  Tracks the generated prefix as a grammar state, produces
    the mask for the next step, and accepts sampled tokens.  Two requests on
    one compiled grammar have different matchers because their prefixes --
    and therefore their permitted continuations -- differ.
"""

from __future__ import annotations

import json
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .grammar import Compiled, State, compile_schema, describe, feed, initial_state, is_complete
from .vocab import Vocab


def canonical_schema(schema: Dict[str, Any]) -> str:
    return json.dumps(schema, sort_keys=True, separators=(",", ":"))


@dataclass
class MaskStats:
    computed: int = 0  # masks built by walking the trie
    cache_hits: int = 0  # masks served from the shared cache
    trie_visits: int = 0  # trie nodes touched while building masks
    mask_seconds: float = 0.0


class CompiledGrammar:
    def __init__(self, schema: Dict[str, Any], vocab: Vocab) -> None:
        self.schema = schema
        self.key = canonical_schema(schema)
        self.vocab = vocab
        t0 = time.perf_counter()
        self.compiled: Compiled = compile_schema(schema)
        self._mask_cache: Dict[State, np.ndarray] = {}
        self.stats = MaskStats()
        # Warm the cache with the initial state so the first token of every
        # request is free.
        self.mask_for(initial_state(self.compiled))
        self.compile_seconds = time.perf_counter() - t0

    # -- mask generation ---------------------------------------------------

    def mask_for(self, state: State) -> np.ndarray:
        """Boolean vector over the vocabulary: True = token allowed next."""
        cached = self._mask_cache.get(state)
        if cached is not None:
            self.stats.cache_hits += 1
            return cached
        t0 = time.perf_counter()
        allowed = np.zeros(len(self.vocab), dtype=bool)
        visits = 0
        # Iterative DFS over the vocabulary trie carrying the matcher state.
        stack: List[Tuple[dict, State]] = [(self.vocab.trie, state)]
        while stack:
            node, st = stack.pop()
            for ch, child in node.items():
                if ch is None:
                    continue
                visits += 1
                nxt = feed(st, ch)
                if nxt is None:
                    continue  # prune the whole subtree
                tid = child.get(None)
                if tid is not None:
                    allowed[tid] = True
                stack.append((child, nxt))
        if is_complete(state):
            allowed[self.vocab.eos_id] = True
        allowed.setflags(write=False)
        self._mask_cache[state] = allowed
        self.stats.computed += 1
        self.stats.trie_visits += visits
        self.stats.mask_seconds += time.perf_counter() - t0
        return allowed

    def precompute(self, max_states: int = 2000) -> int:
        """Explore reachable grammar states breadth-first and cache their masks.

        This is the expensive "preparation" step a server does once per
        unseen grammar: for every state it can reach it records which tokens
        are legal, so live requests mostly hit the cache.  Grammars with free
        strings or numbers have far too many states to enumerate, so the walk
        is capped at ``max_states``; the rest are computed lazily.
        Returns the number of states cached.
        """
        t0 = time.perf_counter()
        start = initial_state(self.compiled)
        seen = {start}
        queue = [start]
        while queue and len(seen) < max_states:
            st = queue.pop(0)
            mask = self.mask_for(st)
            for tid in np.flatnonzero(mask):
                if tid == self.vocab.eos_id:
                    continue
                nxt = self.advance(st, int(tid))
                if nxt is not None and nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
                    if len(seen) >= max_states:
                        break
        self.compile_seconds += time.perf_counter() - t0
        return len(self._mask_cache)

    def advance(self, state: State, token_id: int) -> Optional[State]:
        if token_id == self.vocab.eos_id:
            return state if is_complete(state) else None
        st: Optional[State] = state
        for ch in self.vocab.tokens[token_id]:
            st = feed(st, ch)
            if st is None:
                return None
        return st

    @property
    def cached_states(self) -> int:
        return len(self._mask_cache)


class GrammarCompiler:
    """LRU cache of compiled grammars, one per (schema, vocabulary)."""

    def __init__(self, vocab: Vocab, capacity: int = 32) -> None:
        self.vocab = vocab
        self.capacity = capacity
        self._cache: "OrderedDict[str, CompiledGrammar]" = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.compile_seconds = 0.0

    def get(self, schema: Dict[str, Any]) -> CompiledGrammar:
        key = canonical_schema(schema)
        g = self._cache.get(key)
        if g is not None:
            self.hits += 1
            self._cache.move_to_end(key)
            return g
        self.misses += 1
        g = CompiledGrammar(schema, self.vocab)
        self.compile_seconds += g.compile_seconds
        self._cache[key] = g
        if len(self._cache) > self.capacity:
            self._cache.popitem(last=False)
        return g

    def __len__(self) -> int:
        return len(self._cache)


@dataclass
class Matcher:
    """Per-request position inside the grammar."""

    grammar: CompiledGrammar
    state: State = field(default=None)  # type: ignore[assignment]
    token_ids: List[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.state is None:
            self.state = initial_state(self.grammar.compiled)

    def next_mask(self) -> np.ndarray:
        return self.grammar.mask_for(self.state)

    def accept(self, token_id: int) -> None:
        nxt = self.grammar.advance(self.state, token_id)
        if nxt is None:
            tok = self.grammar.vocab.tokens[token_id]
            raise ValueError(f"token {token_id} ({tok!r}) is not permitted at {describe(self.state)}")
        self.state = nxt
        self.token_ids.append(token_id)

    @property
    def complete(self) -> bool:
        return is_complete(self.state)

    @property
    def text(self) -> str:
        return self.grammar.vocab.decode(self.token_ids)

    def where(self) -> str:
        return describe(self.state)


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    e = np.exp(z)
    return e / e.sum()


def apply_mask(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Set forbidden logits to -inf so softmax assigns them zero probability."""
    out = np.array(logits, dtype=float, copy=True)
    out[~mask] = -math.inf
    return out


def sample(probs: np.ndarray, rng: np.random.Generator, temperature: float = 1.0) -> int:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    if temperature != 1.0:
        logp = np.full_like(probs, -math.inf, dtype=float)
        np.log(probs, out=logp, where=probs > 0)
        probs = softmax(logp / temperature)
    return int(rng.choice(len(probs), p=probs))


@dataclass
class StepTrace:
    position: int
    state: str
    allowed: int
    top_regular: List[Tuple[str, float]]
    top_constrained: List[Tuple[str, float]]
    chosen: str


@dataclass
class GenerationResult:
    text: str
    token_ids: List[int]
    finish_reason: str  # "eos" | "length"
    complete: bool
    steps: int
    trace: List[StepTrace]
    mask_stats_delta: Dict[str, float]


def _top(vocab: Vocab, probs: np.ndarray, k: int) -> List[Tuple[str, float]]:
    idx = np.argsort(-probs)[:k]
    return [(vocab.tokens[i], float(probs[i])) for i in idx if probs[i] > 0]


def generate(
    lm,
    grammar: Optional[CompiledGrammar],
    prompt: str,
    rng: np.random.Generator,
    max_tokens: int = 24,
    temperature: float = 1.0,
    keep_trace: bool = False,
    top_k_trace: int = 4,
) -> GenerationResult:
    """Decode with (``grammar`` given) or without (``None``) constraints.

    The language model is called exactly the same way in both cases; the
    only difference is whether a mask is applied to its logits before
    sampling.
    """
    vocab = lm.vocab
    matcher = Matcher(grammar) if grammar is not None else None
    ids: List[int] = []
    trace: List[StepTrace] = []
    before = (grammar.stats.computed, grammar.stats.cache_hits) if grammar else (0, 0)
    finish = "length"
    for pos in range(max_tokens):
        logits = lm.next_logits(prompt, ids)
        reg = softmax(logits)
        if matcher is not None:
            mask = matcher.next_mask()
            probs = softmax(apply_mask(logits, mask))
        else:
            mask = None
            probs = reg
        tid = sample(probs, rng, temperature)
        if keep_trace:
            trace.append(
                StepTrace(
                    position=pos,
                    state=matcher.where() if matcher else "unconstrained",
                    allowed=int(mask.sum()) if mask is not None else len(vocab),
                    top_regular=_top(vocab, reg, top_k_trace),
                    top_constrained=_top(vocab, probs, top_k_trace),
                    chosen=vocab.tokens[tid],
                )
            )
        if matcher is not None:
            matcher.accept(tid)
        ids.append(tid)
        if tid == vocab.eos_id:
            finish = "eos"
            break
    delta = {}
    if grammar is not None:
        delta = {
            "masks_computed": grammar.stats.computed - before[0],
            "mask_cache_hits": grammar.stats.cache_hits - before[1],
        }
    return GenerationResult(
        text=vocab.decode(ids),
        token_ids=ids,
        finish_reason=finish,
        complete=matcher.complete if matcher else False,
        steps=len(ids),
        trace=trace,
        mask_stats_delta=delta,
    )
