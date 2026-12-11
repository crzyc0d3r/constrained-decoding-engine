"""A deliberately tiny language model that stands in for the GPU side.

The constraint engine does not care what produces the logits.  Here a
smoothed bigram model over the BPE vocabulary, trained on the same corpus,
plays the part.  Two things make it good enough to show the mechanics:

* it assigns real, non-zero probability to tokens the schema forbids
  (``maybe``, prose words, stray punctuation), so unconstrained sampling
  visibly wanders off-format;
* a light "prompt affinity" term nudges tokens that appear in the prompt, so
  the model's *preferred* value shifts with the input -- which is what makes
  the evidence check in :mod:`cdec.validate` meaningful.

To plug in a real model, implement ``vocab`` and ``next_logits(prompt, ids)``
returning one logit per vocabulary entry (last-position logits).
"""

from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np

from .vocab import DEFAULT_CORPUS, Vocab, default_vocab


class BigramLM:
    def __init__(
        self,
        vocab: Vocab,
        corpus: Iterable[str] = DEFAULT_CORPUS,
        smoothing: float = 0.05,
        prompt_boost: float = 1.5,
    ) -> None:
        self.vocab = vocab
        V = len(vocab)
        counts = np.full((V, V), smoothing, dtype=float)
        start = np.full(V, smoothing, dtype=float)
        bos = vocab.eos_id  # reuse EOS as the "previous token" at position 0
        for line in corpus:
            ids = vocab.encode(line) + [vocab.eos_id]
            start[ids[0]] += 1.0
            for a, b in zip([bos] + ids[:-1], ids):
                counts[a, b] += 1.0
        counts[bos, :] = start
        self.log_probs = np.log(counts / counts.sum(axis=1, keepdims=True))
        self.prompt_boost = prompt_boost
        self._boost_cache: dict = {}

    def _prompt_bias(self, prompt: str) -> np.ndarray:
        b = self._boost_cache.get(prompt)
        if b is None:
            low = prompt.lower()
            b = np.zeros(len(self.vocab))
            for tid, tok in enumerate(self.vocab.tokens):
                if len(tok) >= 3 and tok.isalpha() and tok.lower() in low:
                    b[tid] = self.prompt_boost
            self._boost_cache[prompt] = b
        return b

    def next_logits(self, prompt: str, ids: Sequence[int]) -> np.ndarray:
        prev = ids[-1] if ids else self.vocab.eos_id
        return self.log_probs[prev] + self._prompt_bias(prompt)


def default_model(num_merges: int = 160) -> BigramLM:
    vocab = default_vocab(num_merges)
    return BigramLM(vocab)
