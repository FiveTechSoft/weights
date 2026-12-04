"""K0: exact counts and controlled-language facts; no neural weights or NLP claims."""
from collections import Counter
import hashlib
import json
import re

SCHEMA = "k2w-tables-v1"
TOKEN = re.compile(r"[a-z][a-z0-9_]*")
FACT = re.compile(r"([a-z][a-z0-9_]*) (connects|owns) ([a-z][a-z0-9_]*)\.")
RELATIONS = frozenset(("connects", "owns"))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def compile_corpus(lines, *, conflict="reject"):
    """Compile the explicit grammar SUBJECT RELATION OBJECT. No free-text extraction.

    Both relations are functional and injective (inverse queries unambiguous).
    Duplicate assertions preserve provenance; explicit replace updates the forward
    and inverse index atomically, retaining prior assertions in the event log.
    Counts include all source assertions, including superseded ones.
    """
    if conflict not in ("reject", "replace"):
        raise ValueError("invalid conflict policy")
    source = list(lines)
    uni, bi, skip = Counter(), Counter(), Counter()
    forward, reverse, provenance, events = {}, {}, {}, []
    for lineno, line in enumerate(source, 1):
        if not isinstance(line, str):
            raise ValueError(f"line {lineno}: expected string")
        match = FACT.fullmatch(line)
        if match is None:
            raise ValueError(f"line {lineno}: outside controlled grammar")
        s, r, o = match.groups()
        key, inv = (s, r), (r, o)
        old = forward.get(key)
        if old is not None and old != o and conflict == "reject":
            raise ValueError(f"line {lineno}: conflicting forward key {key}")
        if inv in reverse and reverse[inv] != s:
            raise ValueError(f"line {lineno}: inverse collision {inv}")
        if old is not None and old != o:
            del reverse[(r, old)]
            provenance[key] = []
        forward[key], reverse[inv] = o, s
        provenance.setdefault(key, []).append(lineno)
        events.append({"line": lineno, "subject": s, "relation": r, "object": o, "previous": old})
        tokens = TOKEN.findall(line)
        uni.update(tokens)
        bi.update(zip(tokens, tokens[1:]))
        skip.update(zip(tokens, tokens[2:]))
    payload = {
        "schema": SCHEMA, "source_sha256": digest(source), "conflict_policy": conflict,
        "facts": [{"subject": s, "relation": r, "object": o, "lines": provenance[(s, r)]}
                  for (s, r), o in sorted(forward.items())],
        "events": events,
        "unigrams": [[k, n] for k, n in sorted(uni.items())],
        "bigrams": [[*k, n] for k, n in sorted(bi.items())],
        "skipgrams_gap1": [[*k, n] for k, n in sorted(skip.items())],
    }
    return {**payload, "sha256": digest(payload)}


def verify_artifact(artifact):
    """Check integrity and reconstruct from provenance events, not just self-hash."""
    payload = {k: v for k, v in artifact.items() if k != "sha256"}
    if artifact.get("sha256") != digest(payload) or payload.get("schema") != SCHEMA:
        raise ValueError("artifact integrity/schema mismatch")
    lines = [f"{e['subject']} {e['relation']} {e['object']}." for e in payload["events"]]
    if compile_corpus(lines, conflict=payload["conflict_policy"]) != artifact:
        raise ValueError("artifact reconstruction mismatch")
