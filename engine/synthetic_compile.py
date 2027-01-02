"""Convert learned knowledge into a compact WSP artifact.

Compilation is not learning: this module only materialises what the
organism already discovered (code assignment plus context tables),
packed as nibbles, with its byte cost counted. Turning the artifact
into weight modifications is stage 5 (synthetic_weights.py).
"""
import json


def compile_artifact(code, tables):
    """code: symbol -> code; tables: [ctx][code_x][code_y] -> code."""
    return {
        "format": "wsp-synthetic-learner/1",
        "codes": [code[s] for s in sorted(code)],
        "tables": tables,
    }


def artifact_bytes(artifact):
    """Packed cost: one nibble per code and per table cell, + header."""
    cells = sum(len(row) for ctx in artifact["tables"] for row in ctx)
    extra = len(artifact.get("unreliable", []))  # one byte each, packed
    return (len(artifact["codes"]) + cells) // 2 + 16 + extra


def experience_bytes(episodes):
    """Concrete cost at equal accounting: 4 bytes per lived episode."""
    return 4 * len(episodes)


def to_json(artifact):
    return json.dumps(artifact, separators=(",", ":"), sort_keys=True)
