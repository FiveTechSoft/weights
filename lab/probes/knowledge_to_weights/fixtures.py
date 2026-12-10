"""Deterministic synthetic facts and separately generated evaluation questions."""
from dataclasses import dataclass, asdict
import hashlib

from .compile_tables import digest

# These templates are distinct by construction. K0 dev smoke never evaluates sealed.
TEMPLATES = {
    "dev": {"direct": "What does {s} {r}?", "paraphrase": "Name the target of {s}'s {r} relation.",
            "inverse": "Which entity {r} {s}?", "chain": "Follow {r} then {r2} from {s}."},
    "sealed": {"direct": "Give the {r} object for {s}.", "paraphrase": "For relation {r}, which object belongs to subject {s}?",
               "inverse": "Starting at object {s}, reverse relation {r}.", "chain": "Starting with {s}, traverse {r} and subsequently {r2}."},
}


@dataclass(frozen=True)
class Query:
    kind: str
    subject: str
    relation: str
    relation2: str | None = None


@dataclass(frozen=True)
class Example:
    id: str
    prompt: str
    query: Query
    answer: str | None


def fixture(seed=0, groups=25):
    """Four facts per group; object assignments are independent of subject names."""
    if type(seed) is not int or type(groups) is not int or not 1 <= groups <= 25:
        raise ValueError("seed must be int; groups must be in [1,25]")
    # Separate namespaces, stable order via SHA rather than runtime-dependent RNG.
    def perm(prefix):
        return sorted((f"{prefix}{i:03d}" for i in range(groups)),
                      key=lambda x: (hashlib.sha256(f"{seed}:{x}".encode()).digest(), x))
    mids, ends, items, other = (perm(p) for p in ("mid", "end", "item", "other"))
    facts, chains = [], []
    for i, (m, z, a, b) in enumerate(zip(mids, ends, items, other)):
        s = f"sub{i:03d}"
        facts.extend(((s, "connects", m), (m, "connects", z),
                      (s, "owns", a), (m, "owns", b)))
        chains.extend(((s, "connects", "connects", z), (s, "connects", "owns", b)))
    return tuple(f"{s} {r} {o}." for s, r, o in facts), tuple(facts), tuple(chains)


def questions(facts, chains, split):
    """Structured queries are evaluation metadata, not neural compiler inputs."""
    t = TEMPLATES[split]
    result = []
    def add(kind, q, answer):
        prompt = t[kind].format(s=q.subject, r=q.relation, r2=q.relation2)
        result.append(Example(f"{split}:{len(result):04d}", prompt, q, answer))
    for s, r, o in facts:
        add("direct", Query("direct", s, r), o)
        add("paraphrase", Query("paraphrase", s, r), o)
        add("inverse", Query("inverse", o, r), s)
    for s, r, r2, o in chains:
        add("chain", Query("chain", s, r, r2), o)
    for i in range(100):
        add("direct", Query("direct", f"unknown{i:03d}", "owns"), None)
    if len({x.prompt for x in result}) != len(result):
        raise ValueError("duplicate prompt")
    return tuple(result)


def question_hash(examples):
    return digest([asdict(e) for e in examples])
