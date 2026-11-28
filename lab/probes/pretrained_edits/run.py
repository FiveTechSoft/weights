"""Generate frozen examples and exercise the public WSP-Lang entry point."""

import argparse
import itertools
from pathlib import Path
import random
import sys

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from engine import wsplang  # noqa: E402
from engine.verified_model import write_json  # noqa: E402


def materials(source, mode, device):
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)

    def encode(text):
        return tok.encode(text, add_special_tokens=False, verbose=False)

    def word(text):
        ids = encode(text)
        if len(ids) != 1:
            raise ValueError(f"answer is not a single token: {text}")
        return ids[0]

    book = encode((ROOT / "lab/data/shakespeare_char/input.txt").read_text())
    seen = set()

    def controls(quarter):
        out = []
        length, stride, seed, count = (
            (16, 23, 8250, 512 if quarter == 0 else 256) if mode == "neral" else (12, 19, 7349, 64)
        )
        starts = list(range(quarter * len(book) // 4, (quarter + 1) * len(book) // 4 - length - 2, stride))
        random.Random(seed + quarter).shuffle(starts)
        for i in starts:
            ids = tuple(book[i : i + length])
            if ids in seen:
                continue
            seen.add(ids)
            out.append(dict(ids=list(ids), target=book[i + length]))
            if len(out) == count:
                break
        return out

    data = dict(
        name=mode,
        device=device,
        preservation=controls(1 if mode == "vesk" else 0),
        sealed_preservation=controls(2 if mode == "vesk" else 3),
        max_preservation_loss=0.02,
    )
    if mode.startswith("repair"):
        template, answer = {
            "repair-a": ("File {i}. Loran registry status:", " gold"),
            "repair-b": ("File {i}. Tarin registry status:", " silver"),
            "repair-c": ("Archive {i}: alloy grade =", " gold"),
        }[mode]

        def examples(start):
            return [dict(ids=encode(template.format(i=i)), target=word(answer)) for i in range(start, start + 32)]

        data.update(method="native_gate", discovery=examples(100), heldout=examples(700))
    elif mode in ("vesk", "neral"):
        neral = mode == "neral"
        labels = [
            word(w)
            for w in (
                (" north", " south", " east", " west", " home")
                if neral
                else (" red", " blue", " green", " white", " black")
            )
        ]
        left = (
            ["bronze", "coral", "ivory", "pearl", "slate"] if neral else ["amber", "cedar", "lilac", "maple", "olive"]
        )
        prefix = "Card" if neral else "Record"

        def examples(novel, start, n):
            return [
                dict(
                    ids=encode(f"{prefix} {i}. {mode.title()} {left[a]} {b} / {left[a]} {b}"),
                    operands=[a, b],
                    target=labels[((2 * a + 3 * b + 2) if neral else (3 * a + 2 * b + 4)) % 5],
                )
                for a, b in itertools.product(range(5), repeat=2)
                if (b == ((3 * a + 1) if neral else (2 * a + 2)) % 5) == novel
                for i in range(start, start + n)
            ]

        acceptance = 9500 if neral else 8400
        data.update(
            output_tokens=labels,
            min_strength=1.0,
            discovery=examples(False, 3100 if neral else 2010, 8),
            heldout=examples(True, acceptance, 6),
            familiar=examples(False, acceptance, 6),
        )
        if neral:
            data["domain_gate"] = True
    else:
        labels = [word(w) for w in (" red", " blue", " green")]

        def examples(diag, start, n):
            return [
                dict(ids=encode(f"File {i}. Kelm {a} {b}"), operands=[a, b], target=labels[(2 * a + 2 * b + 1) % 3])
                for a, b in itertools.product(range(3), repeat=2)
                if (a == b) == diag
                for i in range(start, start + n)
            ]

        data.update(
            output_tokens=labels,
            discovery=examples(False, 100, 8),
            heldout=examples(True, 700, 6),
            familiar=examples(False, 700, 6),
        )
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--case", choices=["repair-a", "repair-b", "repair-c", "kelm", "vesk", "neral", "compose"], required=True
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--bundles", type=Path, nargs="*")
    args = p.parse_args()
    torch.set_num_threads(6)
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    model = args.model.resolve()
    if args.case == "compose":
        if not args.bundles:
            p.error("compose requires --bundles")
        spec = dict(schema=2, bundles=[str(f.resolve()) for f in args.bundles], overlap="add", device=args.device)
        op = "compose_verified"
    else:
        spec = materials(model, args.case, args.device)
        op = "compile_affine_mod" if args.case in ("kelm", "vesk", "neral") else "repair_columns"
    write_json(root / "spec.json", spec)
    program = root / "run.wspl"
    program.write_text(
        f"experiment native_{args.case.replace('-', '_')}:\nbudgets:\n    allow_write = true\n"
        f'steps:\n    step {op} spec="{root / "spec.json"}" out="{root / "result"}"\n'
    )
    wsplang.DIR_PL = root
    sys.argv = ["wsplang", str(program), "--model", str(model), "--run"]
    wsplang.main()


if __name__ == "__main__":
    main()
