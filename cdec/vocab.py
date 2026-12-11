"""A small byte-pair-encoding vocabulary.

Why a learned subword vocabulary instead of one token per character or per
word?  Because the hard part of constrained decoding is that *real* model
vocabularies do not line up with the grammar.  A value such as ``"closed"``
may be split into ``clo`` + ``sed``, and a single token such as ``":"`` or
``"}`` carries punctuation and text at once.  The constraint engine has to
reason about how the model's actual tokens can continue a partial response,
not about characters or words.  Training BPE on a tiny corpus reproduces
exactly those awkward tokens.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

EOS = "<eos>"


@dataclass
class Vocab:
    """Token table plus the trie used to enumerate continuations quickly."""

    tokens: List[str]
    id_of: Dict[str, int] = field(default_factory=dict)
    eos_id: int = -1
    _trie: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.id_of = {t: i for i, t in enumerate(self.tokens)}
        self.eos_id = self.id_of[EOS]
        self._trie = {}
        for tid, tok in enumerate(self.tokens):
            if tok == EOS:
                continue
            node = self._trie
            for ch in tok:
                node = node.setdefault(ch, {})
            node[None] = tid  # terminal marker -> token id

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def trie(self) -> dict:
        return self._trie

    def encode(self, text: str) -> List[int]:
        """Greedy longest-match tokenisation (what the model would emit)."""
        ids: List[int] = []
        i = 0
        while i < len(text):
            node = self._trie
            best: Optional[Tuple[int, int]] = None  # (end_index, token_id)
            j = i
            while j < len(text) and text[j] in node:
                node = node[text[j]]
                j += 1
                if None in node:
                    best = (j, node[None])
            if best is None:
                raise ValueError(f"character {text[i]!r} is not in the vocabulary")
            ids.append(best[1])
            i = best[0]
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self.tokens[i] for i in ids if i != self.eos_id)


def train_bpe(corpus: Iterable[str], num_merges: int = 160, alphabet: str = "") -> Vocab:
    """Train a deterministic BPE vocabulary over ``corpus``.

    Merges are learned over whole strings (no word boundaries), so pairs that
    straddle punctuation and letters such as ``":"`` or ``e"}`` are fair game.
    Ties in pair frequency are broken lexicographically to keep the result
    stable across runs.
    """
    base = set(alphabet)
    seqs: List[List[str]] = []
    for line in corpus:
        base.update(line)
        seqs.append(list(line))
    merges: List[Tuple[str, str]] = []
    for _ in range(num_merges):
        pairs: Counter = Counter()
        for s in seqs:
            for a, b in zip(s, s[1:]):
                pairs[(a, b)] += 1
        if not pairs:
            break
        best_count = max(pairs.values())
        if best_count < 2:
            break
        a, b = min(p for p, c in pairs.items() if c == best_count)
        merges.append((a, b))
        merged = a + b
        new_seqs = []
        for s in seqs:
            out: List[str] = []
            i = 0
            while i < len(s):
                if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                    out.append(merged)
                    i += 2
                else:
                    out.append(s[i])
                    i += 1
            new_seqs.append(out)
        seqs = new_seqs
    tokens = sorted(base) + [a + b for a, b in merges] + [EOS]
    # de-duplicate while preserving order (a merge can equal a base symbol only
    # if the corpus is degenerate, but be safe)
    seen = set()
    uniq = [t for t in tokens if not (t in seen or seen.add(t))]
    return Vocab(uniq)


# --------------------------------------------------------------------------
# Default corpus: a mix of structured ticket records and prose, so the learned
# tokens include JSON punctuation glued to field names and values.
# --------------------------------------------------------------------------

TICKET_STATUSES = ["open", "closed", "maybe", "pending", "unknown"]

DEFAULT_CORPUS: List[str] = [
    '{"status":"open"}',
    '{"status":"closed"}',
    '{"status":"maybe"}',
    '{"status":"pending"}',
    '{"status":"unknown"}',
    '{"status":"open","priority":1}',
    '{"status":"closed","priority":3}',
    '{"status":"maybe","priority":2}',
    '{"priority":2,"status":"open","assignee":"maria"}',
    '{"assignee":"li","status":"closed","priority":1}',
    '{"status":"pending","assignee":"sam","priority":2}',
    '{"ticket":{"status":"open"},"ok":true}',
    '{"ticket":{"status":"closed"},"ok":false}',
    '{"tags":["billing","login"],"status":"open"}',
    '{"tags":["refund"],"status":"closed"}',
    '{"resolved":true,"status":"closed"}',
    '{"resolved":false,"status":"open"}',
    '{"status":null,"reason":"unclear"}',
    '{"count":12,"status":"open"}',
    '{"count":7,"status":"closed"}',
    '{"team":"billing","status":"open","notes":"customer may be right"}',
    '{"team":"support","status":"closed","notes":"closed after refund"}',
    '{"state":"open","owner":"maria"}',
    '{"state":"closed","owner":"li"}',
    '{"answer":"maybe","confidence":0.4}',
    '{"answer":"open","confidence":0.9}',
    '{"answer":"closed","confidence":0.8}',
    '{"items":[1,2,3],"total":6}',
    '{"items":[],"total":0}',
    '{"score":3.5,"label":"maybe"}',
    '{"score":-1.25,"label":"closed"}',
    "the ticket is still open and the customer is waiting",
    "the ticket was closed after the refund went through",
    "status maybe open maybe closed nobody knows",
    "the status of this ticket is pending review",
    "the customer may be asking about billing or login",
    "closed tickets are archived after thirty days",
    "open tickets are sorted by priority",
    "maybe we should ask the customer again",
    "I cannot determine the status from this message",
    "unknown status, needs triage",
    "the assignee closed it; the customer reopened it",
    "is it open or closed? maybe. nobody confirmed",
    "true false null 0 1 2 3 4 5 6 7 8 9",
    "abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "-.,:;!?()[]{}\"' _",
]


def default_vocab(num_merges: int = 160) -> Vocab:
    return train_bpe(DEFAULT_CORPUS, num_merges=num_merges)
