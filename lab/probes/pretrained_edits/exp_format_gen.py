"""Format/semantic generalization probe for native_gate skills.

Preregistered question: does compiling a native_gate skill from multi-format
discovery yield a gate that transfers to prompt formats absent from discovery,
versus canonical-only discovery? Roadmap priority #1 (format/semantic
generalization over adding counts); prior format audit (PR #17) showed the
canonical-only link does not transfer.

Arms, both compiled from the same stock Qwen2.5-0.5B:
  control    : discovery uses the canonical template only
  treatment  : discovery uses canonical + reordered + question templates
Held-out transfer is measured on four templates (canonical, reordered,
question, fresh) with fresh record indices; "fresh" appears in no discovery
split of either arm. This is descriptive measurement, not a capability
promotion; no weights are changed beyond the two native_gate compiles.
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
TREATMENT_FORMATS = ("canonical", "reordered", "question")
ANSWER = " gold"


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

    target = word(ANSWER)

    def rows(fmt, start, n):
        tmpl = FORMATS[fmt]
        return [dict(ids=encode(tmpl.format(i=i)), target=target) for i in range(start, start + n)]

    def discovery_treatment():
        out = []
        for j in range(32):
            out.extend(rows(TREATMENT_FORMATS[j % len(TREATMENT_FORMATS)], 200 + j, 1))
        return out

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
    heldout = rows("canonical", 300, 32)
    transfer = {fmt: rows(fmt, 700, 32) for fmt in FORMATS}

    arms = {
        "control": rows("canonical", 100, 32),
        "treatment": discovery_treatment(),
    }

    report = {"question": "multi-format discovery vs canonical-only format transfer",
              "formats": FORMATS, "treatment_formats": list(TREATMENT_FORMATS), "arms": {}}
    for name, discovery in arms.items():
        stage = root / name
        stage.mkdir()
        spec = stage / "spec.json"
        write_json(spec, {
            "name": name,
            "discovery": discovery,
            "preservation": preservation,
            "heldout": heldout,
            "sealed_preservation": sealed,
            "max_preservation_loss": 0.02,
            "device": a.device,
            "method": "native_gate",
        })
        result = compile_skill(a.model, spec, stage, {"max_modified_weights": 100000}, modular=False)
        entry = {"compiled": result["passed"], "method": result.get("method"),
                 "base_discovery": result.get("base_discovery"), "reason": result.get("reason")}
        if result["passed"]:
            rt = Decoder(stage / "model", a.device)
            entry["heldout"] = Examples(heldout, rt.config).measure(rt)
            entry["transfer"] = {fmt: Examples(transfer[fmt], rt.config).measure(rt) for fmt in FORMATS}
            del rt
        report["arms"][name] = entry
    write_json(root / "report.json", report)
    print("FORMAT_GEN", report, flush=True)


if __name__ == "__main__":
    main()