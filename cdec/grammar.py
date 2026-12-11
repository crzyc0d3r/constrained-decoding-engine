"""JSON-schema -> character-level grammar matcher.

A matcher *state* is an immutable tuple of frames (a stack).  Feeding one
character returns a new state or ``None`` if the character is illegal there.
Because states are immutable and hashable they can be used as keys in the
mask cache, and "cloning a matcher" is free: two requests that have produced
the same prefix share the same state object.

Supported schema subset (enough for typical structured-output contracts):

* ``{"type": "object", "properties": {...}}``  -- every property is emitted,
  in schema order (compact JSON, no whitespace)
* ``{"type": "string"}`` with optional ``minLength`` / ``maxLength``
* ``{"enum": [...]}`` for any JSON literals (strings, numbers, booleans, null)
* ``{"type": "integer"}`` / ``{"type": "number"}`` with optional ``minimum``
  (only ``minimum >= 0`` is enforced, by forbidding the minus sign) and
  ``maxDigits`` (default 6)
* ``{"type": "boolean"}``, ``{"type": "null"}``
* ``{"type": "array", "items": {...}}`` with ``minItems`` / ``maxItems``
* ``{"type": ["string", "null"]}`` and ``{"anyOf": [...]}`` as long as the
  alternatives start with different characters (null / string / number /
  boolean / object / array are always distinguishable)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Tuple

State = Tuple["Frame", ...]

_STRING_CHARS = frozenset(
    chr(c) for c in range(0x20, 0x7F) if chr(c) not in '"\\'
)
_DIGITS = frozenset("0123456789")


class SchemaError(ValueError):
    pass


# --------------------------------------------------------------------------
# Frames
# --------------------------------------------------------------------------
# step(ch) returns one of:
#   ("stay", new_frame)             consumed ch, still inside this frame
#   ("push", new_self, child)       consumed ch, descended into a child value
#   ("pop",)                        consumed ch and this frame is finished
#   ("end",)                        did NOT consume ch; number/literal may end here
#   None                            ch is illegal


@dataclass(frozen=True)
class Frame:
    def step(self, ch: str):  # pragma: no cover - abstract
        raise NotImplementedError

    def child_done(self) -> "Frame":  # pragma: no cover - only containers
        raise NotImplementedError

    def describe(self) -> str:
        return type(self).__name__


@dataclass(frozen=True)
class LiteralFrame(Frame):
    """Matches exactly one of several literal strings (enums, true/false/null)."""

    options: Tuple[str, ...]
    pos: int = 0

    def step(self, ch: str):
        live = tuple(o for o in self.options if len(o) > self.pos and o[self.pos] == ch)
        if not live:
            return ("end",) if self.can_end else None
        if all(len(o) == self.pos + 1 for o in live):
            return ("pop",)
        return ("stay", replace(self, options=live, pos=self.pos + 1))

    @property
    def can_end(self) -> bool:
        # Numeric literals may share a complete prefix, e.g. 1 and 12.
        return any(len(o) == self.pos for o in self.options)

    def describe(self) -> str:
        return f"literal{list(self.options)}@{self.pos}"


@dataclass(frozen=True)
class StringFrame(Frame):
    min_len: int
    max_len: int
    phase: int = 0  # 0 = expect opening quote, 1 = body
    n: int = 0

    def step(self, ch: str):
        if self.phase == 0:
            return ("stay", replace(self, phase=1)) if ch == '"' else None
        if ch == '"':
            return ("pop",) if self.n >= self.min_len else None
        if ch in _STRING_CHARS and self.n < self.max_len:
            return ("stay", replace(self, n=self.n + 1))
        return None

    def describe(self) -> str:
        return f"string(len={self.n})"


@dataclass(frozen=True)
class NumberFrame(Frame):
    allow_negative: bool
    allow_fraction: bool
    max_digits: int
    phase: int = 0  # 0 start, 1 int digits, 2 after '.', 3 fraction digits
    digits: int = 0
    leading_zero: bool = False

    def step(self, ch: str):
        if self.phase == 0:
            if ch == "-" and self.allow_negative:
                return ("stay", replace(self, phase=0, allow_negative=False))
            if ch in _DIGITS:
                return ("stay", replace(self, phase=1, digits=1, leading_zero=(ch == "0")))
            return None
        if self.phase == 1:
            if ch in _DIGITS and not self.leading_zero and self.digits < self.max_digits:
                return ("stay", replace(self, digits=self.digits + 1))
            if ch == "." and self.allow_fraction:
                return ("stay", replace(self, phase=2, digits=0))
            return ("end",)
        if self.phase == 2:
            return ("stay", replace(self, phase=3, digits=1)) if ch in _DIGITS else None
        if ch in _DIGITS and self.digits < self.max_digits:
            return ("stay", replace(self, digits=self.digits + 1))
        return ("end",)

    @property
    def can_end(self) -> bool:
        return self.phase in (1, 3)

    def describe(self) -> str:
        return f"number(phase={self.phase},digits={self.digits})"


@dataclass(frozen=True)
class ObjectFrame(Frame):
    props: Tuple[Tuple[str, "Compiled"], ...]
    idx: int = 0
    phase: int = 0  # 0 '{', 1 key, 2 ':', 3 value, 4 ',' or '}'
    keypos: int = 0

    def step(self, ch: str):
        if self.phase == 0:
            if ch != "{":
                return None
            if not self.props:
                return ("stay", replace(self, phase=4))
            return ("stay", replace(self, phase=1))
        if self.phase == 1:
            key = json.dumps(self.props[self.idx][0])
            if ch != key[self.keypos]:
                return None
            if self.keypos + 1 == len(key):
                return ("stay", replace(self, phase=2, keypos=0))
            return ("stay", replace(self, keypos=self.keypos + 1))
        if self.phase == 2:
            if ch != ":":
                return None
            child = self.props[self.idx][1].start()
            return ("push", replace(self, phase=3), child)
        if self.phase == 3:  # waiting for child_done; no char is legal here
            return None
        # phase 4
        if ch == "," and self.idx + 1 < len(self.props):
            return ("stay", replace(self, idx=self.idx + 1, phase=1, keypos=0))
        if ch == "}" and self.idx + 1 >= len(self.props):
            return ("pop",)
        return None

    def child_done(self) -> "Frame":
        return replace(self, phase=4)

    def describe(self) -> str:
        names = [p[0] for p in self.props]
        where = {0: "expect '{'", 1: "key", 2: "expect ':'", 3: "value", 4: "expect ',' or '}'"}[self.phase]
        return f"object{names} field={self.idx} {where}"


@dataclass(frozen=True)
class ArrayFrame(Frame):
    item: "Compiled"
    min_items: int
    max_items: int
    count: int = 0
    phase: int = 0  # 0 '[', 1 expect item (or ']'), 2 in item, 3 ',' or ']'
    after_comma: bool = False

    def step(self, ch: str):
        if self.phase == 0:
            return ("stay", replace(self, phase=1)) if ch == "[" else None
        if self.phase == 1:
            if ch == "]" and not self.after_comma and self.count >= self.min_items:
                return ("pop",)
            if self.count < self.max_items:
                child = self.item.start()
                r = child.step(ch)
                if r is None:
                    return None
                return _push_with_first_char(self, child, r)
            return None
        if self.phase == 2:
            return None
        if ch == "," and self.count < self.max_items:
            return ("stay", replace(self, phase=1, after_comma=True))
        if ch == "]" and self.count >= self.min_items:
            return ("pop",)
        return None

    def child_done(self) -> "Frame":
        return replace(self, phase=3, count=self.count + 1, after_comma=False)

    def describe(self) -> str:
        return f"array(items={self.count},phase={self.phase})"


def _push_with_first_char(parent: ArrayFrame, child: Frame, r):
    """Array items start on the same char that proves the item exists."""
    kind = r[0]
    me = replace(parent, phase=2)
    if kind == "stay":
        return ("push", me, r[1])
    if kind == "push":
        # child consumed ch and immediately pushed its own child (nested
        # container whose first char is also a push, e.g. object key?)  Not
        # reachable with the supported schema, but handle generically.
        return ("push2", me, r[1], r[2])
    if kind == "pop":
        return ("stay", parent.child_done())
    return None


@dataclass(frozen=True)
class UnionFrame(Frame):
    alternatives: Tuple["Compiled", ...]

    def step(self, ch: str):
        for alt in self.alternatives:
            f = alt.start()
            r = f.step(ch)
            if r is not None:
                return r
        return None

    def describe(self) -> str:
        return "union" + str([a.kind for a in self.alternatives])


# --------------------------------------------------------------------------
# Schema compilation into frame factories
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Compiled:
    kind: str
    make: Any  # zero-arg callable returning a fresh Frame

    def start(self) -> Frame:
        return self.make()


def compile_schema(schema: Dict[str, Any]) -> Compiled:
    if "enum" in schema:
        opts = tuple(json.dumps(v, separators=(",", ":")) for v in schema["enum"])
        if not opts:
            raise SchemaError("enum must not be empty")
        return Compiled("enum", lambda: LiteralFrame(opts))
    if "anyOf" in schema:
        alts = tuple(compile_schema(s) for s in schema["anyOf"])
        return Compiled("anyOf", lambda: UnionFrame(alts))
    t = schema.get("type")
    if isinstance(t, list):
        alts = tuple(compile_schema({**schema, "type": x}) for x in t)
        return Compiled("union", lambda: UnionFrame(alts))
    if t == "string":
        lo = int(schema.get("minLength", 0))
        hi = int(schema.get("maxLength", 40))
        return Compiled("string", lambda: StringFrame(lo, hi))
    if t in ("integer", "number"):
        neg = schema.get("minimum", -1) < 0
        frac = t == "number"
        md = int(schema.get("maxDigits", 6))
        return Compiled(t, lambda: NumberFrame(neg, frac, md))
    if t == "boolean":
        return Compiled("boolean", lambda: LiteralFrame(("true", "false")))
    if t == "null":
        return Compiled("null", lambda: LiteralFrame(("null",)))
    if t == "object":
        props = tuple((k, compile_schema(v)) for k, v in schema.get("properties", {}).items())
        return Compiled("object", lambda: ObjectFrame(props))
    if t == "array":
        item = compile_schema(schema.get("items", {"type": "string"}))
        lo = int(schema.get("minItems", 0))
        hi = int(schema.get("maxItems", 8))
        return Compiled("array", lambda: ArrayFrame(item, lo, hi))
    raise SchemaError(f"unsupported schema: {json.dumps(schema)[:80]}")


# --------------------------------------------------------------------------
# State transitions
# --------------------------------------------------------------------------


def initial_state(compiled: Compiled) -> State:
    return (compiled.start(),)


def _finish_child(stack: State) -> State:
    """Pop the top frame and tell its parent the value is done."""
    parent_stack = stack[:-1]
    if not parent_stack:
        return ()
    return parent_stack[:-1] + (parent_stack[-1].child_done(),)


def feed(state: State, ch: str) -> Optional[State]:
    """Advance ``state`` by one character; ``None`` if illegal."""
    if not state:
        return None  # output already complete
    top = state[-1]
    r = top.step(ch)
    if r is None:
        return None
    kind = r[0]
    if kind == "stay":
        return state[:-1] + (r[1],)
    if kind == "push":
        return state[:-1] + (r[1], r[2])
    if kind == "push2":
        return state[:-1] + (r[1], r[2], r[3])
    if kind == "pop":
        return _finish_child(state)
    if kind == "end":  # number or complete enum prefix can end before ch
        return feed(_finish_child(state), ch)
    raise AssertionError(kind)


def feed_text(state: State, text: str) -> Optional[State]:
    for ch in text:
        state = feed(state, ch)
        if state is None:
            return None
    return state


def is_complete(state: State) -> bool:
    """True when the output so far is a complete instance of the schema."""
    if not state:
        return True
    if len(state) == 1 and isinstance(state[0], (NumberFrame, LiteralFrame)):
        return state[0].can_end
    return False


def describe(state: State) -> str:
    if not state:
        return "<complete>"
    return " > ".join(f.describe() for f in state)
