#!/usr/bin/env python3
"""Command-line tour of the constrained decoding engine.

    python cli.py demo        regular vs constrained sampling on a ticket-status schema
    python cli.py trace       step-by-step grammar state, mask size and top tokens
    python cli.py cache       one compiled grammar shared by two requests with different prefixes
    python cli.py loadtest    repeated vs unseen schema, serial vs overlapped mask generation
    python cli.py validate    what constrained decoding does NOT check (and how to check it)
    python cli.py all         everything above
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

import numpy as np

from cdec.engine import GrammarCompiler, Matcher, apply_mask, generate, softmax
from cdec.grammar import describe
from cdec.lm import default_model
from cdec.pipeline import HEADER, ServerConfig, run_load_test
from cdec.validate import TICKET_CUES, validate_output

STATUS_SCHEMA = {"type": "object", "properties": {"status": {"enum": ["open", "closed"]}}}
NULLABLE_STATUS_SCHEMA = {"type": "object", "properties": {"status": {"enum": ["open", "closed", None]}}}
TICKET_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"enum": ["open", "closed"]},
        "priority": {"type": "integer", "minimum": 0, "maxDigits": 1},
        "tags": {"type": "array", "items": {"enum": ["billing", "login", "refund"]}, "maxItems": 2},
    },
}

PROMPTS = [
    "ticket 4411: customer says the refund went through, closing this one",
    "ticket 4412: still waiting on the customer, keep it open",
    "ticket 4413: maybe fixed? customer has not confirmed",
    "ticket 4414: login problem, reopened after the fix did not work",
]


def _bar(p: float, width: int = 24) -> str:
    return "#" * int(round(p * width))


def cmd_demo(lm, rng, n: int = 200) -> None:
    print("=" * 72)
    print("DEMO: the same model, with and without a token mask")
    print("=" * 72)
    compiler = GrammarCompiler(lm.vocab)
    g = compiler.get(STATUS_SCHEMA)
    prompt = PROMPTS[2]
    print(f"prompt : {prompt}")
    print(f"schema : {json.dumps(STATUS_SCHEMA)}\n")

    # Distribution at the decision point, before and after masking.
    prefix_ids = lm.vocab.encode('{"status":"')
    m = Matcher(g)
    for t in prefix_ids:
        m.accept(t)
    logits = lm.next_logits(prompt, prefix_ids)
    reg = softmax(logits)
    con = softmax(apply_mask(logits, m.next_mask()))
    print(f'next-token distribution after the prefix {"{"}"status":"  (grammar state: {m.where()})')
    print(f"{'token':<14} {'regular':>8}   {'constrained':>11}")
    for i in np.argsort(-reg)[:6]:
        print(f"{lm.vocab.tokens[i]!r:<14} {reg[i]:>8.3f}   {con[i]:>11.3f}  {_bar(con[i])}")
    print(f"\n{int(m.next_mask().sum())} of {len(lm.vocab)} tokens are permitted here; "
          "forbidden logits are set to -inf and the rest renormalise to 1.\n")

    # Many samples: how often does each path produce something usable?
    for label, grammar in (("regular", None), ("constrained", g)):
        valid = 0
        outs = Counter()
        for _ in range(n):
            r = generate(lm, grammar, prompt, rng, max_tokens=24)
            try:
                obj = json.loads(r.text)
                ok = isinstance(obj, dict) and obj.get("status") in ("open", "closed") and len(obj) == 1
            except json.JSONDecodeError:
                ok = False
            valid += ok
            outs[r.text if ok else "<invalid>"] += 1
        print(f"{label:<12} schema-valid {valid:>3}/{n}   {dict(outs.most_common(3))}")
    print("(<invalid> under 'constrained' means the 24-token budget ran out: a valid prefix, not a schema violation)\n")


def cmd_trace(lm, rng) -> None:
    print("=" * 72)
    print("TRACE: the mask changes at every step because the grammar state moves")
    print("=" * 72)
    compiler = GrammarCompiler(lm.vocab)
    g = compiler.get(TICKET_SCHEMA)
    prompt = PROMPTS[0]
    r = generate(lm, g, prompt, rng, max_tokens=40, keep_trace=True, top_k_trace=3)
    print(f"prompt : {prompt}\nschema : {json.dumps(TICKET_SCHEMA)}\n")
    for s in r.trace:
        print(f"step {s.position:>2}  allowed={s.allowed:>3}/{len(lm.vocab)}  state: {s.state}")
        print(f"         regular     : {[(t, round(p, 3)) for t, p in s.top_regular]}")
        print(f"         constrained : {[(t, round(p, 3)) for t, p in s.top_constrained]}")
        print(f"         chosen      : {s.chosen!r}")
    print(f"\noutput : {r.text}   finish={r.finish_reason} complete={r.complete}")
    print(f"masks computed={r.mask_stats_delta['masks_computed']} cache hits={r.mask_stats_delta['mask_cache_hits']}\n")


def cmd_cache(lm, rng) -> None:
    print("=" * 72)
    print("CACHE: one compiled grammar, two requests, two matchers")
    print("=" * 72)
    compiler = GrammarCompiler(lm.vocab)
    g1 = compiler.get(TICKET_SCHEMA)
    g2 = compiler.get(dict(TICKET_SCHEMA))  # equal schema, different dict object
    print(f"compiler: hits={compiler.hits} misses={compiler.misses} same object={g1 is g2}")
    a, b = Matcher(g1), Matcher(g2)
    for t in lm.vocab.encode('{"status":"open'):
        a.accept(t)
    for t in lm.vocab.encode('{"status":"closed"'):
        b.accept(t)
    print(f"request A prefix {a.text!r:<22} state: {a.where()}")
    print(f"request B prefix {b.text!r:<22} state: {b.where()}")
    ma, mb = a.next_mask(), b.next_mask()
    print(f"request A may continue with: {[lm.vocab.tokens[i] for i in np.flatnonzero(ma)][:8]}")
    print(f"request B may continue with: {[lm.vocab.tokens[i] for i in np.flatnonzero(mb)][:8]}")
    print(f"shared mask cache now holds {g1.cached_states} states; "
          f"stats: computed={g1.stats.computed} hits={g1.stats.cache_hits}")
    before = g1.stats.computed
    c = Matcher(g1)
    for t in lm.vocab.encode('{"status":"closed"'):
        c.accept(t)
    c.next_mask()
    print(f"request C replays B's prefix: masks computed={g1.stats.computed - before} (served from the shared cache)")
    print(f"precompute(): {g1.precompute(300)} states cached up front for this grammar\n")


def cmd_loadtest(lm, gpu_ms: float, n: int) -> None:
    print("=" * 72)
    print("LOAD TEST: repeated vs unseen schema, serial vs overlapped mask generation")
    print("=" * 72)
    print(f"synthetic GPU step = {gpu_ms} ms; mask/compile times are real CPU measurements\n")
    cfg = ServerConfig(gpu_step_ms=gpu_ms)
    res = run_load_test(lm, PROMPTS, TICKET_SCHEMA, n_requests=n, cfg=cfg)
    print(HEADER)
    for r in res:
        print(r.row())
    print("\nc-hit = compile-cache hits, prep = grammar preparation paid by the request,")
    print("m-cmp/m-hit = masks built vs served from the shared per-grammar cache.")
    print("repeated: schema already compiled and precomputed; unseen: fresh schema, precomputed")
    print("at compile time (prep is paid, steps hit the cache); unseen-lazy: fresh schema, no")
    print("precompute (prep is near zero, every new state builds its mask during decoding).")
    print("TTFT absorbs preparation; TPOT shows the per-step mask cost, which overlap hides")
    print("behind the GPU step whenever the mask is faster than the forward pass. Try")
    print("--gpu-ms 0.005 to see the mask-bound regime where overlap matters.\n")


def cmd_validate(lm, rng) -> None:
    print("=" * 72)
    print("VALIDATE: what the constraint does not check")
    print("=" * 72)
    compiler = GrammarCompiler(lm.vocab)
    g = compiler.get(STATUS_SCHEMA)
    cases = [
        ("evidence", PROMPTS[1], 8, STATUS_SCHEMA),  # open ticket; model may still say closed
        ("truncation", PROMPTS[0], 1, STATUS_SCHEMA),  # token limit cuts the output
        ("refusal", PROMPTS[2], 8, NULLABLE_STATUS_SCHEMA),  # schema allows null
    ]
    for name, prompt, max_tokens, schema in cases:
        gg = compiler.get(schema)
        print(f"[{name}] prompt: {prompt}")
        if name == "refusal":
            rep = validate_output('{"status":null}', schema, source_text=prompt,
                                  grounded_fields=["status"], cues=TICKET_CUES, refusal_fields=["status"])
            print(f"    output={chr(123)+chr(34)+'status'+chr(34)+':null'+chr(125)!r:<24} finish=eos    -> {rep.summary()}   (abstention routed, not treated as an answer)")
        for _ in range(3):
            r = generate(lm, gg, prompt, rng, max_tokens=max_tokens)
            rep = validate_output(
                r.text, schema, r.finish_reason, r.complete,
                source_text=prompt, grounded_fields=["status"], cues=TICKET_CUES,
                refusal_fields=["status"],
            )
            print(f"    output={r.text!r:<24} finish={r.finish_reason:<6} -> {rep.summary()}")
        print()
    print("Constrained decoding fixed the *shape*; the application still decides whether the")
    print("value is grounded, whether the model abstained, and whether generation finished.\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["demo", "trace", "cache", "loadtest", "validate", "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-ms", type=float, default=20.0, help="synthetic GPU step for the load test")
    ap.add_argument("--requests", type=int, default=12, help="requests per load-test scenario")
    args = ap.parse_args(argv)
    lm = default_model()
    rng = np.random.default_rng(args.seed)
    cmds = {
        "demo": lambda: cmd_demo(lm, rng),
        "trace": lambda: cmd_trace(lm, rng),
        "cache": lambda: cmd_cache(lm, rng),
        "loadtest": lambda: cmd_loadtest(lm, args.gpu_ms, args.requests),
        "validate": lambda: cmd_validate(lm, rng),
    }
    for name in (cmds if args.command == "all" else [args.command]):
        cmds[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
