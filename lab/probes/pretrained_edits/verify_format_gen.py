"""Verification for the format-generalization probe (roadmap priority #1).

(a) Measure the STOCK base model on the same held-out transfer rows used by
    exp_format_gen.py. Expect ~0: rules out that the compiled gate merely
    inherits knowledge the base already had.
(b) Interference test. Compile the Loran native_gate skill AFTER a Tarin
    native_gate skill (chained models, reserved units, prior-discovery
    screening) and re-measure its format transfer. If transfer collapses,
    prior-skill interference — not the compile itself — is what broke format
    transfer in the PR #17 five-skill audit.
"""
import argparse
import random
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from engine.native_skill import run as compile_skill  # noqa: E402
from engine.pretrained_decoder import Decoder  # noqa: E402
from engine.verified_model import Examples, write_json  # noqa: E402

FORMATS = {
    "canonical": "File {i}. Loran registry status:",
    "reordered": "Loran registry status (record {i}):",
    "question": "For record {i}, what is the registry status of Loran? Answer:",
    "fresh": "Registry lookup, record {i}, Loran, status:",
}
TARIN_CANONICAL = "File {i}. Tarin registry status:"
LORAN_ANSWER = " gold"
TARIN_ANSWER = " silver"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)

    def encode(s):
        return tok.encode(s, add_special_tokens=False, verbose=False)

    def word(s):
        ids = encode(s)
        if len(ids) != 1:
            raise ValueError("expected single output token")
        return ids[0]

    loran_target = word(LORAN_ANSWER)
    tarin_target = word(TARIN_ANSWER)

    def loran_rows(fmt, start, n):
        return [dict(ids=encode(FORMATS[fmt].format(i=i)), target=loran_target)
                for i in range(start, start + n)]

    def tarin_rows(start, n):
        return [dict(ids=encode(TARIN_CANONICAL.format(i=i)), target=tarin_target)
                for i in range(start, start + n)]

    book = encode((ROOT / "lab/data/shakespeare_char/input.txt").read_text())

    def prose(quarter, count):
        seen = set()
        out = []
        length, stride, seed = 12, 19, 7349
        starts = list(range(quarter * len(book) // 4, (quarter + 1) * len(book) // 4 - length - 2, stride))
        random.Random(seed + quarter).shuffle(starts)
        for i in starts:
            ids = tuple(book[i:i + length])
            if ids in seen:
                continue
            seen.add(ids)
            out.append(dict(ids=list(ids), target=book[i + length]))
            if len(out) == count:
                break
        if len(out) != count:
            raise ValueError("insufficient prose controls")
        return out

    preservation = prose(0, 64)
    sealed = prose(3, 64)
    transfer = {fmt: loran_rows(fmt, 700, 32) for fmt in FORMATS}

    report = {"formats": FORMATS}

    # (a) stock base on the transfer rows
    base_rt = Decoder(a.model, a.device)
    report["base_transfer"] = {fmt: Examples(transfer[fmt], base_rt.config).measure(base_rt)
                               for fmt in FORMATS}
    del base_rt

    # (b) interference: Tarin first, then Loran on top of Tarin's model
    tarin_stage = root / "tarin"
    tarin_stage.mkdir()
    tarin_spec = tarin_stage / "spec.json"
    tarin_discovery = tarin_rows(400, 32)
    write_json(tarin_spec, {
        "name": "tarin", "discovery": tarin_discovery, "preservation": preservation,
        "heldout": tarin_rows(500, 32), "sealed_preservation": sealed,
        "max_preservation_loss": 0.02, "device": a.device, "method": "native_gate",
    })
    tarin_result = compile_skill(a.model, tarin_spec, tarin_stage,
                                 {"max_modified_weights": 100000}, modular=False)
    report["tarin_compiled"] = tarin_result["passed"]

    loran_stage = root / "loran"
    loran_stage.mkdir()
    loran_spec = loran_stage / "spec.json"
    write_json(loran_spec, {
        "name": "loran", "discovery": loran_rows("canonical", 100, 32),
        "preservation": preservation, "heldout": loran_rows("canonical", 300, 32),
        "sealed_preservation": sealed, "max_preservation_loss": 0.02,
        "device": a.device, "method": "native_gate",
    })
    loran_result = compile_skill(
        tarin_stage / "model", loran_spec, loran_stage, {"max_modified_weights": 100000},
        modular=False, reserved_units=tarin_result["selected_units"],
        prior_discovery=tarin_discovery)
    report["loran_compiled"] = loran_result["passed"]
    report["loran_base_discovery"] = loran_result.get("base_discovery")

    if loran_result["passed"]:
        rt = Decoder(loran_stage / "model", a.device)
        report["loran_heldout"] = Examples(loran_rows("canonical", 300, 32), rt.config).measure(rt)
        report["loran_transfer"] = {fmt: Examples(transfer[fmt], rt.config).measure(rt)
                                    for fmt in FORMATS}
        del rt
    else:
        report["loran_reason"] = loran_result.get("reason")

    write_json(root / "report.json", report)
    print("VERIFY_FORMAT_GEN", report, flush=True)


if __name__ == "__main__":
    main()