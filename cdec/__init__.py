"""constrained-decoding-engine: grammar-constrained token sampling from scratch.

The package is split along the same seams a real inference server uses:

- vocab     : a byte-pair-style subword vocabulary (tokens mix punctuation and text)
- grammar   : JSON-schema -> immutable character-level matcher state
- engine    : compiled grammar (shared), per-request matcher, logit masking, sampling
- lm        : a tiny bigram language model standing in for the GPU-side model
- pipeline  : latency model for serial vs overlapped mask generation + load test
- validate  : application-level checks that run after decoding
"""

__all__ = ["vocab", "grammar", "engine", "lm", "pipeline", "validate"]
__version__ = "0.1.0"
