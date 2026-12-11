"""Application-level validation that runs *after* constrained decoding.

Constrained decoding guarantees the output's structure and permitted
values.  It does not guarantee that the output is finished, that it answers
the question, or that the value it chose is supported by the input.  Those
checks still belong to the application:

1. **Completion** -- a response cut off by the token limit is only a valid
   *prefix*; ``finish_reason == "length"`` or an incomplete matcher state
   means the payload must not be used.
2. **Parsing + schema** -- defence in depth; cheap, and the only check that
   works when the server-side constraint was not applied.
3. **Refusal / abstention** -- when the schema allows ``null`` or an explicit
   "unknown" value, the application has to route that case instead of
   treating it as an answer.
4. **Evidence** -- a ``"status":"closed"`` can satisfy the schema while the
   ticket is open.  For fields that must be grounded in the input, require
   that the chosen value (or one of its cue words) actually appears there.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class ValidationReport:
    ok: bool
    payload: Optional[Any]
    errors: List[str] = field(default_factory=list)
    truncated: bool = False
    refused: bool = False
    unsupported: List[str] = field(default_factory=list)

    def summary(self) -> str:
        if self.ok:
            return "ok" + (" (refusal)" if self.refused else "")
        return "; ".join(self.errors)


_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
}


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's True == 1 coercion."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return left == right


def check_schema(value: Any, schema: Dict[str, Any], path: str = "$") -> List[str]:
    """Minimal JSON-schema checker for the subset the grammar supports."""
    errs: List[str] = []
    if "enum" in schema:
        if not any(_json_equal(value, option) for option in schema["enum"]):
            errs.append(f"{path}: {value!r} not in enum {schema['enum']}")
        return errs
    if "anyOf" in schema:
        if all(check_schema(value, s, path) for s in schema["anyOf"]):
            errs.append(f"{path}: {value!r} matches none of anyOf")
        return errs
    t = schema.get("type")
    types = t if isinstance(t, list) else [t]
    if t is not None and not any(_TYPE_CHECKS[x](value) for x in types):
        errs.append(f"{path}: expected {t}, got {type(value).__name__}")
        return errs
    if isinstance(value, dict) and "properties" in schema:
        for k, sub in schema["properties"].items():
            if k not in value:
                errs.append(f"{path}.{k}: missing")
            else:
                errs.extend(check_schema(value[k], sub, f"{path}.{k}"))
    if isinstance(value, list) and "items" in schema:
        if len(value) < schema.get("minItems", 0):
            errs.append(f"{path}: fewer than minItems")
        if len(value) > schema.get("maxItems", 10**9):
            errs.append(f"{path}: more than maxItems")
        for i, item in enumerate(value):
            errs.extend(check_schema(item, schema["items"], f"{path}[{i}]"))
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0) or len(value) > schema.get("maxLength", 10**9):
            errs.append(f"{path}: string length out of range")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and "minimum" in schema:
        if value < schema["minimum"]:
            errs.append(f"{path}: below minimum")
    return errs


def _get(payload: Any, dotted: str) -> Any:
    cur = payload
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def validate_output(
    text: str,
    schema: Dict[str, Any],
    finish_reason: str = "eos",
    complete: bool = True,
    source_text: Optional[str] = None,
    grounded_fields: Sequence[str] = (),
    cues: Optional[Dict[str, Sequence[str]]] = None,
    refusal_fields: Sequence[str] = (),
    refusal_values: Sequence[Any] = (None, "unknown"),
) -> ValidationReport:
    """Run the four post-decoding checks and return a report.

    ``grounded_fields`` are dotted paths (``"ticket.status"``) whose value
    must be supported by ``source_text``; ``cues`` maps a value to the words
    that count as support (default: the value itself).  ``refusal_fields``
    are paths whose value in ``refusal_values`` marks an abstention.
    """
    # 1. completion
    if finish_reason == "length" or not complete:
        return ValidationReport(False, None, ["truncated: output is at most a valid prefix"], truncated=True)
    # 2. parse + schema
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as e:
        return ValidationReport(False, None, [f"not JSON: {e.msg}"])
    errs = check_schema(payload, schema)
    if errs:
        return ValidationReport(False, payload, errs)
    # 3. refusal
    refused = any(_get(payload, f) in refusal_values for f in refusal_fields)
    # 4. evidence
    unsupported: List[str] = []
    if source_text is not None:
        low = source_text.lower()
        for f in grounded_fields:
            v = _get(payload, f)
            if v is None or (refused and f in refusal_fields):
                continue
            words = list((cues or {}).get(str(v), [str(v)]))
            if not any(re.search(r"\b" + re.escape(w.lower()) + r"\b", low) for w in words):
                unsupported.append(f)
                errs.append(f"{f}={v!r} is not supported by the input")
    return ValidationReport(not errs, payload, errs, refused=refused, unsupported=unsupported)


TICKET_CUES: Dict[str, Sequence[str]] = {
    "open": ["open", "reopened", "still waiting", "unresolved", "pending"],
    "closed": ["closed", "resolved", "refund went through", "fixed", "done"],
}
