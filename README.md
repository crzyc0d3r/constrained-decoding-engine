# constrained-decoding-engine

A from-scratch, CPU-only implementation of **grammar-constrained decoding**:
the technique an inference server uses to make a language model's output
follow a JSON schema *while the tokens are being sampled*, rather than
validating (and retrying) after the fact.

Everything runs in well under a second with no GPU and no API key. The
language model is a tiny bigram model over a learned BPE vocabulary; the
constraint engine, however, is built the way production engines such as
[XGrammar](https://github.com/mlc-ai/xgrammar),
[Outlines](https://github.com/dottxt-ai/outlines) and
[llguidance](https://github.com/guidance-ai/llguidance) are built, and the
vLLM-style serving loop around it is modelled explicitly.

## What it demonstrates

| Question | Where the answer is |
| --- | --- |
| How does a schema remove `"maybe"` from the sampling distribution? | `cdec/engine.py::apply_mask` -- forbidden logits become `-inf`, softmax renormalises the rest (`python cli.py demo`) |
| Why does the mask change at every step? | `cdec/grammar.py` -- the matcher tracks the output's position inside the grammar; each accepted token moves the state and the legal set changes (`python cli.py trace`) |
| Why is this harder than checking words? | `cdec/vocab.py` -- BPE produces tokens such as `":"`, `closed"}` and `clo`/`sed`; the engine must reason about how the model's *actual* tokens can continue the partial output |
| What can the server reuse across requests? | `cdec/engine.py::GrammarCompiler` + `CompiledGrammar` -- one compiled grammar and one mask cache per schema, shared; one `Matcher` per request, because prefixes differ (`python cli.py cache`) |
| Can mask generation overlap the GPU step? | `cdec/pipeline.py` -- serial vs overlapped latency model and a load test that separates a repeated schema (cache hit) from an unseen one (preparation cost) (`python cli.py loadtest`) |
| What does constrained decoding *not* guarantee? | `cdec/validate.py` -- completion/truncation, refusal, and whether the chosen value is actually supported by the input (`python cli.py validate`) |

## How it works

### 1. Masking logits, not post-processing text

At each step the model scores every vocabulary entry. The constraint engine
computes a boolean mask of the tokens that are legal at the current grammar
state, sets the forbidden logits to `-inf`, and samples from the renormalised
distribution. Both permitted values can still be chosen; the grammar decides
what is *legal*, the model decides what is *likely*.

```
next-token distribution after the prefix {"status":"
token           regular   constrained
'maybe'           0.307         0.000
'pending'         0.069         0.000
'open"}'          0.035         0.438  ##########
'closed"}'        0.035         0.438  ##########
'closed","'       0.035         0.000

regular      schema-valid   0/200
constrained  schema-valid 200/200
```

### 2. A grammar state machine over characters, a trie over tokens

`cdec/grammar.py` compiles a JSON-schema subset into frames (object, enum,
string, number, array, union). A matcher state is an **immutable tuple of
frames**; feeding a character returns a new state or `None`. Immutability
gives two things for free: cloning a matcher costs nothing, and states are
hashable, so they key the mask cache.

To build a mask, the engine walks the vocabulary **trie** depth-first while
feeding each character into the matcher state. A rejected character prunes
the whole subtree, so a 240-token vocabulary costs tens to a few hundred node
visits per mask rather than a per-token re-scan. End-of-sequence is legal
only when the grammar is in a complete state.

```mermaid
flowchart LR
    subgraph req["per request"]
        P["prefix<br/>{&quot;status&quot;:&quot;"] --> M["Matcher<br/>state = (ObjectFrame field=0 value,<br/>LiteralFrame [&quot;open&quot;,&quot;closed&quot;] @1)"]
        M -->|next_mask| K["mask over vocab<br/>8 / 240 tokens legal"]
        K --> S["logits + mask → softmax → sample"]
        S -->|accept token| M
    end
    subgraph shared["shared per schema"]
        C["CompiledGrammar<br/>schema → frames<br/>vocab trie<br/>mask cache: state → mask"]
    end
    M -. "mask_for(state)" .-> C
    L["BigramLM<br/>(stands in for the GPU)"] --> S
```

### 3. What is shared and what is not

```mermaid
flowchart TB
    GC["GrammarCompiler<br/>LRU: canonical schema → CompiledGrammar"]
    GC --> G1["CompiledGrammar A<br/>(trie, mask cache, stats)"]
    GC --> G2["CompiledGrammar B"]
    G1 --> M1["Matcher — request 1<br/>prefix {&quot;status&quot;:&quot;open"]
    G1 --> M2["Matcher — request 2<br/>prefix {&quot;status&quot;:&quot;closed&quot;"]
    G1 --> M3["Matcher — request 3<br/>same prefix as 2 → mask is a cache hit"]
    G2 --> M4["Matcher — request 4"]
```

Two requests on the same schema share the compiled grammar and the mask
cache. Each still needs its own matcher, because its generated prefix -- and
therefore the set of permitted continuations -- is different. A request that
reaches a grammar state another request already visited pays nothing for
the mask. `CompiledGrammar.precompute()` walks reachable states breadth-first
up front (bounded, since free strings and numbers have unbounded state
spaces), which is the "preparation" cost an unseen schema incurs.

### 4. Latency: serial vs overlapped mask generation

```mermaid
sequenceDiagram
    participant CPU as CPU (constraint engine)
    participant GPU as GPU (model forward)
    Note over CPU,GPU: serial
    GPU->>GPU: logits for step t
    GPU->>CPU: logits ready
    CPU->>CPU: build mask for state t
    CPU->>CPU: sample
    Note over CPU,GPU: overlapped
    par
        GPU->>GPU: logits for step t
    and
        CPU->>CPU: build mask for state t (state known once token t-1 accepted)
    end
    CPU->>CPU: sample (waits for both)
```

The load test times the CPU half for real (this engine's actual mask and
compile work) and models the GPU half as a fixed per-token cost. It reports
time-to-first-token (which absorbs grammar preparation on unseen schemas)
separately from time-per-output-token (which shows the per-step mask cost
and how much of it overlap hides):

```
scenario           reqs c-hit    prep ms   TTFT ms   TPOT ms  m-cmp  m-hit  mask ms
repeated/serial       8     7       1.05     21.06    20.002      0    155   0.0021
unseen/serial         8     0       4.35     24.35    20.002      0    119   0.0023
unseen-lazy/serial    8     0       0.09     20.09    20.072    111      8   0.0670
repeated/overlap      8     7       0.94     20.94    20.000      0    155   0.0021
unseen/overlap        8     0       2.89     22.89    20.000      0    119   0.0015
unseen-lazy/overlap   8     0       0.06     20.06    20.000    111      8   0.0598
```

### 5. What still needs application-level validation

Constrained decoding fixes structure and permitted values. It does not know
whether the ticket is really closed, whether the model wanted to abstain, or
whether the response was cut off by the token limit. `cdec/validate.py`
runs those checks after decoding:

| Check | Failure it catches |
| --- | --- |
| completion | `finish_reason == "length"` or an incomplete grammar state: the payload is at most a valid *prefix* |
| parse + schema | defence in depth when the server-side constraint was not applied |
| refusal | a schema that allows `null` / `"unknown"` lets the model say "insufficient evidence" instead of forcing a permitted value -- the application must route that case |
| evidence | `"status":"closed"` satisfies the schema even when the input says the ticket is open; grounded fields must be supported by cue words in the input |

## Code map

```
constrained-decoding-engine/
├── cli.py                 Command-line tour: demo | trace | cache | loadtest | validate | all
├── cdec/
│   ├── __init__.py
│   ├── vocab.py           Deterministic BPE trainer + Vocab (token trie, greedy encode/decode).
│   │                      Trained on a small ticket corpus so tokens mix punctuation and text.
│   ├── grammar.py         JSON-schema subset → immutable frame stack (ObjectFrame, LiteralFrame,
│   │                      StringFrame, NumberFrame, ArrayFrame, UnionFrame); feed()/feed_text()/
│   │                      is_complete() are the state transitions.
│   ├── engine.py          CompiledGrammar (vocab trie + shared mask cache + precompute),
│   │                      GrammarCompiler (LRU by canonical schema), Matcher (per-request state),
│   │                      apply_mask/softmax/sample, generate() with optional step trace.
│   ├── lm.py              BigramLM: smoothed bigram logits over the BPE vocab with a light prompt
│   │                      affinity term. Swap in any object with .vocab and .next_logits().
│   ├── pipeline.py        Server (compile → precompute → masked decode loop with real CPU timing),
│   │                      ServerConfig (synthetic GPU ms, overlap on/off), run_load_test().
│   └── validate.py        validate_output(): completion, parse+schema, refusal, evidence checks.
├── tests/test_cdec.py     53 tests: vocab, grammar acceptance/rejection, masking, EOS, cache
│                          sharing, precompute, numeric-enum prefixes, temperature, typed
│                          enum validation and load-test invariants.
├── requirements.txt
└── .gitignore
```

How the pieces fit: `cli.py` builds a `BigramLM` (`lm.py`) whose vocabulary
comes from `vocab.py`; a `GrammarCompiler` (`engine.py`) turns a schema into
a `CompiledGrammar` whose transitions live in `grammar.py`; `generate()` or
`pipeline.Server` runs the decode loop, masking the model's logits with the
`Matcher`'s current mask; `validate.py` inspects the finished text.

## Supported schema subset

`object` (all properties emitted in the first compiled schema's order, compact JSON without
whitespace), `string` (`minLength`/`maxLength`, no escapes), `enum` of any
JSON literals, `integer`/`number` (`minimum >= 0` forbids the sign,
`maxDigits`), `boolean`, `null`, `array` (`items`, `minItems`/`maxItems`),
`type: [..]` unions and `anyOf` whose alternatives start with different
characters. Optional properties, `pattern`, escapes and whitespace are
deliberately out of scope; the structure is the point, not JSON-schema
coverage.

Equivalent schemas with reordered property dictionaries share a compiled
grammar and retain that first compilation's field order. Numeric `minimum`
is a sign restriction in the grammar: `minimum: 5` still permits `0` during
decoding; post-decoding validation enforces the actual bound. The CPU mask
timings are measured, while GPU timing and overlap are simulated; this is
an educational subset rather than a production grammar engine.

The Python `generate()` API accepts a positive, finite `temperature`.
Temperature scaling preserves exactly zero probability for forbidden tokens.

## Run it

```bash
pip install -r requirements.txt
python cli.py all                       # every demo, ~1 s
python cli.py demo                      # regular vs constrained on {"status": open|closed}
python cli.py trace                     # per-step grammar state, mask size, top tokens
python cli.py cache                     # one compiled grammar, several matchers
python cli.py loadtest --requests 16    # repeated vs unseen schema, serial vs overlap
python cli.py loadtest --gpu-ms 0.005   # mask-bound regime where overlap visibly matters
python cli.py validate                  # truncation, refusal and evidence checks
python -m pytest -q                     # 53 tests
```

Use `--seed N` to change the sampled outputs.

## Plugging in a real model

The engine only needs an object with a `.vocab` (`cdec.vocab.Vocab`, built
from the model's token strings) and `.next_logits(prompt, token_ids)`
returning one logit per vocabulary entry. The grammar matcher works on the
decoded characters of each token, so byte-level tokenizers need their tokens
decoded to text first (the same step XGrammar performs when it binds a
grammar to a tokenizer). For production use, prefer a serving engine's
structured-output options (for example vLLM's `guided_json` / structured
outputs backed by XGrammar) -- this repository exists to show what those
options do underneath.
