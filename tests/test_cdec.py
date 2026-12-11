import json

import numpy as np
import pytest

from cdec.engine import GrammarCompiler, Matcher, apply_mask, generate, sample, softmax
from cdec.grammar import SchemaError, compile_schema, feed_text, initial_state, is_complete
from cdec.lm import default_model
from cdec.pipeline import ServerConfig, run_load_test
from cdec.validate import TICKET_CUES, check_schema, validate_output
from cdec.vocab import Vocab, train_bpe

STATUS = {"type": "object", "properties": {"status": {"enum": ["open", "closed"]}}}
NESTED = {
    "type": "object",
    "properties": {
        "ticket": {
            "type": "object",
            "properties": {
                "status": {"enum": ["open", "closed", None]},
                "priority": {"type": "integer", "minimum": 0},
            },
        },
        "tags": {"type": "array", "items": {"type": "string", "maxLength": 8}, "maxItems": 3},
        "ok": {"type": "boolean"},
        "note": {"type": ["string", "null"]},
        "score": {"type": "number"},
    },
}


@pytest.fixture(scope="module")
def lm():
    return default_model()


def accepts(schema, text):
    st = feed_text(initial_state(compile_schema(schema)), text)
    return st is not None and is_complete(st)


def prefix_ok(schema, text):
    return feed_text(initial_state(compile_schema(schema)), text) is not None


# --- vocabulary -----------------------------------------------------------

def test_bpe_merges_punctuation_with_text(lm):
    toks = set(lm.vocab.tokens)
    assert '":"' in toks  # punctuation-only merged token
    assert any(t.endswith('"}') and t[:-2].isalpha() for t in toks)  # text glued to punctuation
    assert lm.vocab.decode(lm.vocab.encode('{"status":"closed"}')) == '{"status":"closed"}'


def test_bpe_is_deterministic():
    a = train_bpe(["abab abab", "abc abc"], num_merges=5).tokens
    b = train_bpe(["abab abab", "abc abc"], num_merges=5).tokens
    assert a == b


# --- grammar --------------------------------------------------------------

@pytest.mark.parametrize(
    "text,ok",
    [
        ('{"status":"open"}', True),
        ('{"status":"closed"}', True),
        ('{"status":"maybe"}', False),
        ('{"status":"open"', False),
        ('{"status": "open"}', False),  # whitespace is not part of the compact grammar
        ('{"state":"open"}', False),
    ],
)
def test_enum_object(text, ok):
    assert accepts(STATUS, text) is ok


@pytest.mark.parametrize(
    "text,ok",
    [
        ('{"ticket":{"status":"open","priority":12},"tags":["a","bb"],"ok":true,"note":null,"score":1.5}', True),
        ('{"ticket":{"status":null,"priority":0},"tags":[],"ok":false,"note":"x","score":-2}', True),
        ('{"ticket":{"status":"open","priority":-1},"tags":[],"ok":true,"note":null,"score":1}', False),
        ('{"ticket":{"status":"open","priority":01},"tags":[],"ok":true,"note":null,"score":1}', False),
        ('{"ticket":{"status":"open","priority":1},"tags":[,],"ok":true,"note":null,"score":1}', False),
        ('{"ticket":{"status":"open","priority":1},"tags":["a",],"ok":true,"note":null,"score":1}', False),
        ('{"ticket":{"status":"open","priority":1},"tags":["a","b","c","d"],"ok":true,"note":null,"score":1}', False),
        ('{"ticket":{"status":"open","priority":1},"tags":["toolongstring"],"ok":true,"note":null,"score":1}', False),
        ('{"ticket":{"status":"open","priority":1},"tags":[],"ok":true,"note":null,"score":1.}', False),
    ],
)
def test_nested_schema(text, ok):
    assert accepts(NESTED, text) is ok


def test_top_level_number_is_complete_while_extensible():
    st = feed_text(initial_state(compile_schema({"type": "integer"})), "12")
    assert is_complete(st)
    assert feed_text(st, "3") is not None


@pytest.mark.parametrize("literal", ["1", "12", "123", "1.5", "-1", "-12"])
def test_numeric_enum_prefixes_at_root_and_in_containers(literal):
    enum = {"enum": [1, 12, 123, 1.5, -1, -12]}
    assert accepts(enum, literal)
    assert accepts({"type": "object", "properties": {"n": enum}}, '{"n":' + literal + '}')
    assert accepts({"type": "array", "items": enum}, '[' + literal + ',1]')
    assert not accepts(enum, literal + "4")


def test_numeric_enum_mask_allows_eos_and_longer_value():
    vocab = Vocab(["<eos>", "1", "2", "3", "}"])
    matcher = Matcher(GrammarCompiler(vocab).get({"enum": [1, 12]}))
    matcher.accept(vocab.id_of["1"])
    mask = matcher.next_mask()
    assert mask[vocab.eos_id] and mask[vocab.id_of["2"]]
    assert not mask[vocab.id_of["3"]] and not mask[vocab.id_of["}"]]
    matcher.accept(vocab.id_of["2"])
    assert matcher.complete and matcher.next_mask().sum() == 1


def test_prefix_tracking():
    assert prefix_ok(STATUS, '{"stat')
    assert not prefix_ok(STATUS, '{"stax')
    assert prefix_ok(STATUS, '{"status":"clo')
    assert not prefix_ok(STATUS, '{"status":"clx')


def test_unsupported_schema_raises():
    with pytest.raises(SchemaError):
        compile_schema({"type": "date"})


# --- engine ---------------------------------------------------------------

def test_mask_forbids_illegal_tokens_and_renormalises(lm):
    g = GrammarCompiler(lm.vocab).get(STATUS)
    m = Matcher(g)
    for t in lm.vocab.encode('{"status":"'):
        m.accept(t)
    mask = m.next_mask()
    v = lm.vocab
    assert not mask[v.id_of["maybe"]]
    assert mask[v.id_of['open"}']]
    assert mask[v.id_of['closed"}']]
    probs = softmax(apply_mask(lm.next_logits("x", []), mask))
    assert probs[~mask].sum() == 0
    assert abs(probs.sum() - 1) < 1e-9


def test_eos_only_when_complete(lm):
    g = GrammarCompiler(lm.vocab).get(STATUS)
    m = Matcher(g)
    assert not m.next_mask()[lm.vocab.eos_id]
    for t in lm.vocab.encode('{"status":"open"}'):
        m.accept(t)
    assert m.complete
    assert m.next_mask()[lm.vocab.eos_id]
    assert int(m.next_mask().sum()) == 1


def test_matcher_rejects_illegal_token(lm):
    g = GrammarCompiler(lm.vocab).get(STATUS)
    m = Matcher(g)
    with pytest.raises(ValueError):
        m.accept(lm.vocab.id_of["maybe"])


@pytest.mark.parametrize("temperature", [0.001, 0.5, 2.0, 1000.0])
def test_temperature_keeps_forbidden_tokens_at_zero(temperature):
    probs = softmax(apply_mask(np.zeros(3), np.array([True, False, False])))
    rng = np.random.default_rng(0)
    assert {sample(probs, rng, temperature) for _ in range(100)} == {0}


@pytest.mark.parametrize("temperature", [0, -1, float("inf"), float("nan")])
def test_temperature_rejects_invalid_values(temperature):
    with pytest.raises(ValueError, match="positive and finite"):
        sample(np.array([1.0, 0.0]), np.random.default_rng(0), temperature)


def test_constrained_generation_always_valid(lm):
    g = GrammarCompiler(lm.vocab).get(NESTED)
    rng = np.random.default_rng(1)
    for _ in range(20):
        r = generate(lm, g, "open ticket priority", rng, max_tokens=80)
        assert r.finish_reason == "eos" and r.complete
        assert not check_schema(json.loads(r.text), NESTED)


def test_regular_generation_mostly_invalid(lm):
    rng = np.random.default_rng(1)
    bad = 0
    for _ in range(20):
        r = generate(lm, None, "maybe fixed?", rng, max_tokens=24)
        try:
            bad += json.loads(r.text).get("status") not in ("open", "closed")
        except (json.JSONDecodeError, AttributeError):
            bad += 1
    assert bad >= 15


def test_compile_cache_shares_grammar_and_masks(lm):
    c = GrammarCompiler(lm.vocab)
    g1 = c.get(STATUS)
    g2 = c.get(json.loads(json.dumps(STATUS)))
    assert g1 is g2 and c.hits == 1 and c.misses == 1
    a, b = Matcher(g1), Matcher(g2)
    for t in lm.vocab.encode('{"status":"closed"'):
        a.accept(t)
        b.accept(t)
    computed = g1.stats.computed
    a.next_mask()
    after_a = g1.stats.computed
    b.next_mask()
    assert after_a == computed + 1 and g1.stats.computed == after_a  # b hit a's mask


def test_precompute_caches_every_enum_state(lm):
    g = GrammarCompiler(lm.vocab).get(STATUS)
    n = g.precompute(1000)
    before = g.stats.computed
    rng = np.random.default_rng(3)
    for _ in range(5):
        generate(lm, g, "p", rng, max_tokens=24)
    assert g.stats.computed == before  # nothing new to build
    assert n >= 3


# --- validation -----------------------------------------------------------

def test_validate_truncation():
    rep = validate_output('{"status":"open', STATUS, finish_reason="length", complete=False)
    assert rep.truncated and not rep.ok


def test_validate_schema_and_evidence():
    assert validate_output('{"status":"open"}', STATUS).ok
    assert not validate_output('{"status":"maybe"}', STATUS).ok
    rep = validate_output('{"status":"closed"}', STATUS, source_text="still waiting, keep it open",
                          grounded_fields=["status"], cues=TICKET_CUES)
    assert not rep.ok and rep.unsupported == ["status"]
    rep = validate_output('{"status":"closed"}', STATUS, source_text="refund went through",
                          grounded_fields=["status"], cues=TICKET_CUES)
    assert rep.ok


@pytest.mark.parametrize("value,option,ok", [
    (True, 1, False), (False, 0, False), (1, True, False),
    ([True], [1], False), ({"x": False}, {"x": 0}, False),
    (1.0, 1, True), ({"x": [1.0, True]}, {"x": [1, True]}, True),
])
def test_enum_validation_preserves_json_types(value, option, ok):
    assert (not check_schema(value, {"enum": [option]})) is ok


def test_validate_refusal():
    schema = {"type": "object", "properties": {"status": {"enum": ["open", "closed", None]}}}
    rep = validate_output('{"status":null}', schema, source_text="??", grounded_fields=["status"],
                          refusal_fields=["status"])
    assert rep.ok and rep.refused


# --- pipeline -------------------------------------------------------------

def test_load_test_runs_and_overlap_never_slower(lm):
    res = run_load_test(lm, ["a", "b"], STATUS, n_requests=3, cfg=ServerConfig(gpu_step_ms=1.0))
    names = [r.name for r in res]
    assert "repeated/serial" in names and "unseen-lazy/overlap" in names
    by = {r.name: r for r in res}
    assert by["repeated/serial"].compile_hits == 2
    assert by["unseen/serial"].compile_hits == 0
    assert by["unseen-lazy/serial"].masks_computed > 0
    for mode in ("repeated", "unseen", "unseen-lazy"):
        assert by[f"{mode}/overlap"].mean_tpot_ms <= by[f"{mode}/serial"].mean_tpot_ms + 1e-6
