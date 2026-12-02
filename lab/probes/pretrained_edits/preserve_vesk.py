"""Fixed VESK recovery experiment: one legacy arm and one constrained arm."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from engine import native_skill  # noqa: E402
from engine.verified_model import write_json  # noqa: E402
from run import materials  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=False)
    base = materials(args.model, "vesk", args.device)
    reports = {}
    for name in ("legacy", "preserving"):
        cfg = dict(base)
        if name == "preserving":
            cfg.update(domain_gate=True, preserving_fit=True)
        stage = args.out / name
        stage.mkdir()
        spec = stage / "spec.json"
        write_json(spec, cfg)
        reports[name] = native_skill.run(
            args.model, spec, stage, {"max_modified_weights": 100000}, modular=True
        )
        write_json(stage / "report.json", reports[name])
    write_json(args.out / "report.json", reports)
    print(json.dumps({k: {n: v.get(n) for n in
          ("passed", "reason", "tasks", "preservation_before", "preservation_after", "selected")}
          for k, v in reports.items()}), flush=True)


if __name__ == "__main__":
    main()
