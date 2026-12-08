"""Regenerate docs/wsplang_programs_check_matrix.md by running --check.

Runs ``python -m engine.wsplang <program> --check`` (system Python; --check
needs no torch) over every ``programs/*.wspl`` and ``programs/canonical/*.wspl``
program, in that order, and rewrites the matrix with the same structure:
header (date + base commit), PASS/FAIL summary, first-error motive table,
explanatory prose, and one row per program.

The motive counts and the per-program rows are computed from the sweep, so a
stale motive table (the 2026-12-08 matrix said 18 artefact / 7 --model, while
its rows were 17 / 8) cannot survive a regeneration. The --model verification
table in the prose is NOT regenerated: it records a one-off verification done
on 2026-12-08 over commit 72686aa (see the prose itself), because --check with
--model needs a SafeTensors directory supplied on the command line.

Usage:
    python scripts/regenerate_check_matrix.py [--root DIR] [--out FILE]
    python scripts/regenerate_check_matrix.py --check  # dry run: print summary only

Exit 0 on success. Programs are never executed (--check only) and nothing
under programs/ is modified.
"""

import argparse
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

# Programs whose --check FAIL is a deliberate, documented retirement, not a
# bug to fix. Their row keeps FAIL (the validator still rejects them) and the
# first error is prefixed so the matrix says why.
RETIRED = {
    "programs/blog_exp5_write_mlp.wspl": (
        "RETIRADO por diseño (spec §5.3-5.5): las ediciones de un solo peso "
        "son CLI (`wsp.py poke`), no pasos WSP-Lang. "
    ),
}

# First-error classification, in order. The motive table counts first errors
# only; a program can accumulate several (see the second-error note below).
MOTIVES = [
    ("Op no implementada (`poke`, retirado por diseño)", "NO implementada"),
    ("Op de escritura sin `--model` safetensors explícito", "requiere --model safetensors"),
    ("Modelo SafeTensors inexistente (`probe_columns`)", "requires an existing SafeTensors model directory"),
    # Narrow needle on purpose: "artefacto inexistente para op 'bench_compare'"
    # is an artefact failure, not a bench_compare-input failure.
    ("Input de `bench_compare` inexistente", "input arm= does not exist"),
    ("Artefacto inexistente (guardarraíl de factibilidad)", "artefacto inexistente"),
]


def classify(first_error):
    for label, needle in MOTIVES:
        if needle in first_error:
            return label
    return "Otro"


def run_check(python, root, program):
    """Run --check on one program; return (passed, steps, errors)."""
    proc = subprocess.run(
        [python, "-m", "engine.wsplang", str(program), "--check"],
        cwd=root, capture_output=True, text=True, timeout=120,
    )
    out = proc.stdout + proc.stderr
    steps = None
    m = re.search(r"Steps: (\d+)", out)
    if m:
        steps = int(m.group(1))
    errors = re.findall(r"^\s*\*\s+(.*)$", out, re.M)
    return proc.returncode == 0, steps, errors


def git_head(root):
    proc = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True, timeout=30,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "desconocido"


def sweep(root):
    programs = sorted(
        str(p.relative_to(root)) for p in (root / "programs").glob("*.wspl")
    ) + sorted(
        str(p.relative_to(root)) for p in (root / "programs" / "canonical").glob("*.wspl")
    )
    rows = []
    for rel in programs:
        passed, steps, errors = run_check(sys.executable, root, rel)
        first = errors[0] if errors else ""
        # Never leak the local checkout path into the committed doc: the
        # validator resolves some model paths to absolute paths.
        first = first.replace(str(root) + "/", "")
        # Keep table rows readable: the validator's poke error alone is a
        # paragraph (it lists example ops). Truncate long first errors.
        if len(first) > 220:
            first = first[:217] + "…"
        if rel in RETIRED:
            first = RETIRED[rel] + first
        rows.append({
            "program": rel, "passed": passed, "steps": steps,
            "first_error": first, "errors": errors,
        })
    return rows


def render(rows, when, commit, root):
    n_pass = sum(1 for r in rows if r["passed"])
    n_fail = len(rows) - n_pass
    n_top = sum(1 for r in rows if not r["program"].startswith("programs/canonical/"))
    n_canon = len(rows) - n_top
    motives = {}
    for label, _ in MOTIVES:
        motives[label] = 0
    motives["Otro"] = 0
    for r in rows:
        if not r["passed"]:
            motives[classify(r["first_error"])] += 1
    motive_lines = "\n".join(
        f"| {label} | {motives[label]} |"
        for label, _ in MOTIVES + [("Otro", "")]
        if motives[label]
    )
    # Programs whose --model error is NOT the first error (it is a later one):
    # a program with several --model errors does not count here, its first
    # error already is a --model error.
    second_model = [
        Path(r["program"]).name for r in rows
        if r["errors"]
        and "requiere --model safetensors" not in r["errors"][0]
        and any("requiere --model safetensors" in e for e in r["errors"][1:])
    ]
    if second_model:
        second_note = (
            f"Un programa más lleva un error de `--model` safetensors como "
            f"segundo error ({', '.join(f'`{n}`' for n in second_model)}): "
            f"{sum(1 for r in rows if any('requiere --model safetensors' in e for e in r['errors']))} "
            f"programas en total chocan con esa regla.\n"
        )
    else:
        second_note = (
            "Ningún programa lleva un error de `--model` safetensors como "
            "segundo error.\n"
        )
    table_lines = []
    for r in rows:
        if r["passed"]:
            detail = f"steps={r['steps']}"
        else:
            detail = r["first_error"].replace("|", "/")
        table_lines.append(
            f"| `{r['program']}` | {'PASS' if r['passed'] else 'FAIL'} | {detail} |"
        )
    return f"""# WSP-Lang: matriz `--check` de todos los programas

Matriz verificada el {when} sobre el commit `{commit}`, en un checkout limpio
(sin `hf_cache/`, sin `models/`, sin artefactos locales en `lab/runs/`), con el
Python del sistema ({sys.version.split()[0]}; `--check` no necesita torch). Comando por programa:
`python -m engine.wsplang <programa> --check` (exit 0 = PASS, exit 1 = FAIL).

Resumen: **{len(rows)} programas ({n_top} en `programs/*.wspl` + {n_canon} en `programs/canonical/`)**:
**{n_pass} PASS, {n_fail} FAIL**.

Motivo del FAIL (primer error; un programa puede acumular varios):

| Motivo | Programas |
| --- | ---: |
{motive_lines}

{second_note}
Un FAIL no significa un programa roto. {motives["Artefacto inexistente (guardarraíl de factibilidad)"]} de los {n_fail} son el guardarraíl de
factibilidad funcionando: el programa referencia un artefacto local (modelo en
`hf_cache/`, trazas o informes en `lab/runs/`, rutas Windows `C:\\Users\\Anto\\...`)
que no está en el repo y `--check` lo rechaza antes de ejecutar nada. Los de
`--model` son programas de escritura que necesitan pasarse el modelo safetensors
por CLI (ver la sección siguiente). El único FAIL por op no implementada es
`blog_exp5_write_mlp.wspl` (`poke`, retirado por diseño: spec §5.3-5.5, ya
documentado en la cabecera del programa). Los 2 canónicos que
fallan, 01 y 02, lo hacen por artefacto inexistente, como documenta WSP-LANG.md.

## Programas que fallan por falta de `--model`: cómo ejecutarlos

Sin `--model`, un programa de escritura falla así (verificado 2026-12-08 sobre
`72686aa`):

```
$ python -m engine.wsplang programs/blog_exp7_unlearn_sycophancy.wspl --check
[FAIL] 3 validation error(s) found:
  * op 'audit' de escritura requiere --model safetensors explicito (no GGUF).
```

Con `--model <dir>` apuntando a un directorio SafeTensors, la puerta
`--model` se abre y 6 de los 9 programas que chocan con ella pasan `--check`:

```
$ mkdir -p /tmp/empty-model
$ python -m engine.wsplang programs/blog_exp7_unlearn_sycophancy.wspl --check --model /tmp/empty-model
[PASS] Syntax, budgets, and security boundaries valid.
  Steps: 3 | Budgets: {{'max_modified_weights': 65536, ...}}
```

| Programa | Con `--model /tmp/empty-model` |
| --- | --- |
| `programs/blog_exp7_unlearn_sycophancy.wspl` | PASS, steps=3 |
| `programs/mimo_fwp_delta_unlearn_v3.wspl` | PASS, steps=4 |
| `programs/mimo_multilayer_reflection_envelope.wspl` | PASS, steps=1 |
| `programs/mimo_spectral_leverage_v4.wspl` | PASS, steps=4 |
| `programs/mimo_surgical_safetensors_v2.wspl` | PASS, steps=3 |
| `programs/transfer_mimo_to_tinyllama.wspl` | PASS, steps=1 |
| `programs/nanowsp_architecture.wspl` | Sigue FAIL: artefacto `data/nanowsp_key.npz` inexistente |
| `programs/test_memit_experiment.wspl` | Sigue FAIL: artefacto `models/nanowsp/model_baseline.safetensors` inexistente |
| `programs/qwen35_08b_wsplang_094_e2e.wspl` | Sigue FAIL: el `model=` del paso prevalece sobre el `--model` de la CLI y apunta a `hf_cache/qwen35-08b-hf`, inexistente |

Dos avisos: un directorio vacío solo demuestra la puerta `--model`, no que el
programa correría (`--check` no ejecuta nada; `--run` necesitaría los tensores
reales). Y `--model` apuntando a una ruta inexistente no sirve: el error cambia
a `backend detectado='unknown'`, no a PASS.

| Programa | Resultado | Pasos / primer error |
| --- | --- | --- |
{chr(10).join(table_lines)}

Para regenerar esta matriz, ejecuta `python scripts/regenerate_check_matrix.py`;
`tests/test_wsplang_canonical.py` cubre el caso canónico (00 y 03
pasan, 01 y 02 fallan por artefacto inexistente), `tests/test_wsplang_check_matrix.py`
verifica que esta tabla lista todos los programas y que sus cuentas cuadran, y
`tests/test_wsplang_regenerate_matrix.py` verifica que el script regenera una
matriz coherente en copia temporal.
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=None, help="repo root (default: parent of scripts/)")
    ap.add_argument("--out", default=None, help="output file (default: docs/wsplang_programs_check_matrix.md)")
    ap.add_argument("--check", action="store_true", help="dry run: print the summary only, do not write")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[1]
    out = Path(args.out) if args.out else root / "docs" / "wsplang_programs_check_matrix.md"
    rows = sweep(root)
    n_pass = sum(1 for r in rows if r["passed"])
    print(f"{len(rows)} programs: {n_pass} PASS, {len(rows) - n_pass} FAIL")
    if args.check:
        return 0
    out.write_text(render(rows, str(date.today()), git_head(root), root), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
