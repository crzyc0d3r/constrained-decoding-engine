"""Latency model for a constrained-decoding server and a small load test.

Every decode step has two halves:

* the GPU computes next-token logits for the request (modelled as a fixed
  ``gpu_step_ms`` -- this project has no GPU, so this part is synthetic);
* the CPU produces the token mask for the current grammar state (this part
  is *real*: it is the time :class:`cdec.engine.CompiledGrammar` actually
  spends walking the vocabulary trie, or near zero on a cache hit).

Sampling needs both.  In **serial** mode the mask is built after the logits
arrive, so the two costs add.  In **overlapped** mode the CPU starts the
mask as soon as the previous token is accepted -- the grammar state is known
then -- while the GPU runs the forward pass, so the step costs the longer of
the two instead of the sum.

The load test separates two things a single latency number would blur:

* **time to first token** includes grammar preparation, which is paid only
  when the schema has not been seen (compile cache miss);
* **time per output token** shows the cost of applying the constraint on
  every step, with or without overlap.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .engine import CompiledGrammar, GrammarCompiler, Matcher, apply_mask, sample, softmax


@dataclass
class ServerConfig:
    gpu_step_ms: float = 20.0  # synthetic forward-pass time per token
    overlap: bool = True  # build the next mask while the GPU runs
    precompute_states: int = 400  # BFS budget when compiling an unseen grammar


@dataclass
class RequestTiming:
    schema_key: str
    compile_cache_hit: bool
    prepare_ms: float  # grammar preparation paid by this request (0 on hit)
    steps: int
    mask_ms: List[float] = field(default_factory=list)  # real CPU time per step
    masks_computed: int = 0
    mask_cache_hits: int = 0
    complete: bool = False
    text: str = ""

    def step_latency_ms(self, cfg: ServerConfig) -> List[float]:
        if cfg.overlap:
            return [max(cfg.gpu_step_ms, m) for m in self.mask_ms]
        return [cfg.gpu_step_ms + m for m in self.mask_ms]

    def ttft_ms(self, cfg: ServerConfig) -> float:
        first = self.step_latency_ms(cfg)[0] if self.mask_ms else cfg.gpu_step_ms
        return self.prepare_ms + first

    def tpot_ms(self, cfg: ServerConfig) -> float:
        lat = self.step_latency_ms(cfg)
        return mean(lat[1:]) if len(lat) > 1 else (lat[0] if lat else 0.0)


class Server:
    """A single-tenant decode loop with a shared grammar compiler."""

    def __init__(self, lm, cfg: Optional[ServerConfig] = None, compiler: Optional[GrammarCompiler] = None):
        self.lm = lm
        self.cfg = cfg or ServerConfig()
        self.compiler = compiler or GrammarCompiler(lm.vocab)

    def _prepare(self, schema: Dict[str, Any]) -> tuple:
        misses_before = self.compiler.misses
        t0 = time.perf_counter()
        g = self.compiler.get(schema)
        hit = self.compiler.misses == misses_before
        if not hit and self.cfg.precompute_states > 0:
            g.precompute(self.cfg.precompute_states)
        return g, hit, (time.perf_counter() - t0) * 1000.0

    def serve(self, prompt: str, schema: Dict[str, Any], rng: np.random.Generator, max_tokens: int = 40) -> RequestTiming:
        g, hit, prepare_ms = self._prepare(schema)
        timing = RequestTiming(schema_key=g.key, compile_cache_hit=hit, prepare_ms=prepare_ms, steps=0)
        matcher = Matcher(g)
        ids: List[int] = []
        for _ in range(max_tokens):
            c0, h0 = g.stats.computed, g.stats.cache_hits
            t0 = time.perf_counter()
            mask = matcher.next_mask()  # CPU half
            timing.mask_ms.append((time.perf_counter() - t0) * 1000.0)
            timing.masks_computed += g.stats.computed - c0
            timing.mask_cache_hits += g.stats.cache_hits - h0
            logits = self.lm.next_logits(prompt, ids)  # "GPU" half
            tid = sample(softmax(apply_mask(logits, mask)), rng)
            matcher.accept(tid)
            ids.append(tid)
            if tid == self.lm.vocab.eos_id:
                break
        timing.steps = len(ids)
        timing.complete = matcher.complete
        timing.text = self.lm.vocab.decode(ids)
        return timing


@dataclass
class ScenarioResult:
    name: str
    requests: int
    compile_hits: int
    mean_prepare_ms: float
    mean_ttft_ms: float
    mean_tpot_ms: float
    masks_computed: int
    mask_cache_hits: int
    mean_mask_ms: float

    def row(self) -> str:
        return (
            f"{self.name:<18} {self.requests:>4} {self.compile_hits:>5} "
            f"{self.mean_prepare_ms:>10.2f} {self.mean_ttft_ms:>9.2f} {self.mean_tpot_ms:>9.3f} "
            f"{self.masks_computed:>6} {self.mask_cache_hits:>6} {self.mean_mask_ms:>8.4f}"
        )


HEADER = (
    f"{'scenario':<18} {'reqs':>4} {'c-hit':>5} {'prep ms':>10} {'TTFT ms':>9} {'TPOT ms':>9} "
    f"{'m-cmp':>6} {'m-hit':>6} {'mask ms':>8}"
)


def summarise(name: str, timings: Sequence[RequestTiming], cfg: ServerConfig) -> ScenarioResult:
    all_mask = [m for t in timings for m in t.mask_ms]
    return ScenarioResult(
        name=name,
        requests=len(timings),
        compile_hits=sum(t.compile_cache_hit for t in timings),
        mean_prepare_ms=mean(t.prepare_ms for t in timings),
        mean_ttft_ms=mean(t.ttft_ms(cfg) for t in timings),
        mean_tpot_ms=mean(t.tpot_ms(cfg) for t in timings),
        masks_computed=sum(t.masks_computed for t in timings),
        mask_cache_hits=sum(t.mask_cache_hits for t in timings),
        mean_mask_ms=mean(all_mask) if all_mask else 0.0,
    )


def unseen_schema(i: int) -> Dict[str, Any]:
    """A family of schemas that are all different, to defeat the compile cache."""
    return {
        "type": "object",
        "properties": {
            f"field{i}": {"enum": ["open", "closed"]},
            "priority": {"type": "integer", "minimum": 0, "maxDigits": 2},
        },
    }


def run_load_test(lm, prompts: Sequence[str], repeated_schema: Dict[str, Any], n_requests: int = 12, cfg: Optional[ServerConfig] = None, seed: int = 0) -> List[ScenarioResult]:
    """Compare repeated-schema traffic with unseen-schema traffic, serial vs overlapped."""
    cfg = cfg or ServerConfig()
    results: List[ScenarioResult] = []
    for overlap in (False, True):
        mode = "overlap" if overlap else "serial"
        c = ServerConfig(gpu_step_ms=cfg.gpu_step_ms, overlap=overlap, precompute_states=cfg.precompute_states)
        rng = np.random.default_rng(seed)
        srv = Server(lm, c)
        rep = [srv.serve(prompts[i % len(prompts)], repeated_schema, rng) for i in range(n_requests)]
        results.append(summarise(f"repeated/{mode}", rep, c))
        rng = np.random.default_rng(seed)
        srv = Server(lm, c)
        uns = [srv.serve(prompts[i % len(prompts)], unseen_schema(i), rng) for i in range(n_requests)]
        results.append(summarise(f"unseen/{mode}", uns, c))
        lazy = ServerConfig(gpu_step_ms=cfg.gpu_step_ms, overlap=overlap, precompute_states=0)
        rng = np.random.default_rng(seed)
        srv = Server(lm, lazy)
        lz = [srv.serve(prompts[i % len(prompts)], unseen_schema(i), rng) for i in range(n_requests)]
        results.append(summarise(f"unseen-lazy/{mode}", lz, lazy))
    return results
