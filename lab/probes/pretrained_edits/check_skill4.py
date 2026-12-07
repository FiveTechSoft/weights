"""Standalone stage-4 gate check: link a repair-d skill onto the certified 3-skill model.

Reproduces exactly what engine/native_linker.link does for the next stage, but
without re-running stages 0..2: the reserved units, prior discovery and remaining
coordinate budget are read from the certified 3-skill link report. This answers
"is repair-d a viable 4th skill?" cheaply, before committing to a full link.
"""

import argparse
import json
from pathlib import Path
import sys

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from engine import native_skill  # noqa: E402
from engine.verified_model import write_json  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, type=Path, help="certified 3-skill model directory")
    p.add_argument("--link3", required=True, type=Path, help="3-skill link run dir (report + stages)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--template", default="File {i}. Orien registry status:")
    p.add_argument("--answer", default=" bronze")
    a = p.parse_args()
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)

    def encode(text):
        return tok.encode(text, add_special_tokens=False, verbose=False)

    def word(text):
        ids = encode(text)
        if len(ids) != 1:
            raise ValueError(f"answer is not a single token: {text!r}")
        return ids[0]

    target = word(a.answer)
    rep = json.load(open(a.link3 / "report.json"))
    reserved = rep["allocated_units"]
    budget = {"max_modified_weights": 100000 - rep["modified_coordinates"]}
    prior = []
    for i in range(len(rep["stages"])):
        prior.extend(json.load(open(a.link3 / f"stage-{i}" / "spec.json"))["discovery"])

    base = json.load(open(a.link3 / "stage-0" / "spec.json"))
    spec = {
        "name": "repair-d",
        "device": a.device,
        "method": "native_gate",
        "max_preservation_loss": base["max_preservation_loss"],
        "preservation": base["preservation"],
        "sealed_preservation": base["sealed_preservation"],
        "discovery": [dict(ids=encode(a.template.format(i=i)), target=target) for i in range(100, 132)],
        "heldout": [dict(ids=encode(a.template.format(i=i)), target=target) for i in range(1700, 1732)],
    }
    a.out.mkdir(parents=True, exist_ok=True)
    spec_path = a.out / "spec.json"
    write_json(spec_path, spec)
    stage = a.out / "stage"
    stage.mkdir(exist_ok=True)
    result = native_skill.run(a.model, spec_path, stage, budget, modular=False,
                              reserved_units=reserved, prior_discovery=prior)
    write_json(a.out / "result.json", result)
    print("CHECK passed:", result["passed"], flush=True)
    print("base_discovery:", result["base_discovery"], flush=True)
    print("selected_units:", result["selected_units"], flush=True)
    print("reason:", result.get("reason"), flush=True)
    print("prior_retained:", result.get("prior_discovery_retained"), "/", result.get("prior_discovery_total"), flush=True)
    print("tasks:", json.dumps(result.get("tasks", {})), flush=True)
    print("preservation:", result.get("preservation_before"), "->", result.get("preservation_after"), flush=True)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()