"""Servidor MCP para WSP-Lang 1.0.0 (stdio; opencode lo lanza).

Expone el ciclo completo de investigación: inspección de pesos, compilación
de programas .wspl, edición de espacio de pesos con política de seguridad,
evaluación y registro de experimentos.
"""
import json
import subprocess
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("wsplang")
ROOT = Path(__file__).resolve().parent.parent
ENGINE = str(ROOT / "engine" / "wsplang.py")
WSP = str(ROOT / "wsp.py")
DIR_PROGRAMS = ROOT / "programs"
DIR_RECHALLENGES = ROOT / "retos" / "wsplang"
DIR_RETO_CHALLENGES = ROOT / "challenges"
DIR_SERVED = ROOT / "servidos"
DIR_RUNS = ROOT / "rig_runs"


def _run(script, *args, timeout=1800):
    """Ejecuta un script del repo y devuelve su stdout como dict/lista."""
    p = subprocess.run(
        [sys.executable, script, *args],
        capture_output=True, text=True, timeout=timeout,
        cwd=ROOT, stdin=subprocess.DEVNULL
    )
    if p.returncode != 0:
        return {"error": p.stderr[-800:] or p.stdout[-800:]}
    try:
        return json.loads(p.stdout)
    except Exception:
        return {"raw": p.stdout[-2000:]}


# ---------------- inspección de pesos ----------------

@mcp.tool()
def wsp_info(gguf: str = "") -> dict:
    """Metadatos del modelo GGUF: arquitectura, nº de tensores, tipos de cuantización."""
    target = gguf or str(ROOT / "hf_cache" / "mimo-gguf" / "MiMo-V2.6-Distill-Qwen-9B-Q6_K.gguf")
    return _run(WSP, "info", target)


@mcp.tool()
def wsp_tensors(gguf: str = "", pattern: str = "*") -> dict:
    """Lista tensores del GGUF que casan con el patrón glob (default '*').
    Devuelve nombre, shape, tipo y tamaño por tensor."""
    target = gguf or str(ROOT / "hf_cache" / "mimo-gguf" / "MiMo-V2.6-Distill-Qwen-9B-Q6_K.gguf")
    return _run(WSP, "tensors", target, pattern)


@mcp.tool()
def wsp_stats(gguf: str, tensor: str, ev: str = "rows", k: int = 8, base: str = "") -> dict:
    """Estadísticas de un tensor: normas por filas/columnas con cuantiles p50/p90/p95/p99
    y top-k por norma. ev='rows'|'cols'. Si base se da, compara contra ese modelo."""
    args = [WSP, "stats", gguf, tensor, ev, "-k", str(k)]
    if base:
        args += ["--base", base]
    return _run(*args)


@mcp.tool()
def wsp_rows(gguf: str, tensor: str, rng: str, n: int = 8, full: bool = False) -> dict:
    """Inspecciona filas concretas de un tensor. rng es 'i0' o 'i0:i1'."""
    args = [WSP, "rows", gguf, tensor, rng, "-n", str(n)]
    if full:
        args.append("-full")
    return _run(*args)


@mcp.tool()
def wsp_delta(base: str, dist: str, tensor: str, k: int = 10, d: str = "rows") -> dict:
    """Delta relativo entre dos modelos sobre un tensor: cuantiles de drift y top-k filas
    más alteradas. Es la herramienta de localización de E1-E5."""
    return _run(WSP, "delta", base, dist, tensor, "-k", str(k), "-d", d)


@mcp.tool()
def wsp_diff(a: str, b: str, tensor: str = "*", frac: float = 0.005) -> dict:
    """Compara dos GGUF y cuenta pesos modificados por tensor (umbral relativo frac)."""
    return _run(WSP, "diff", a, b, tensor, "-frac", str(frac))


@mcp.tool()
def wsp_sha(gguf: str) -> dict:
    """SHA-256 completo de un GGUF: huella de identidad para require_sha en ediciones."""
    return _run(WSP, "sha", gguf)


# ---------------- presupuesto ----------------

@mcp.tool()
def budget_status() -> dict:
    """Consumo del journal frente a los límites del PROTOCOL (read<=200, write<=20, fwd<=6).
    Las operaciones que excedan el límite serán bloqueadas por el motor."""
    return _run(WSP, "budget")


# ---------------- compilación WSP-Lang ----------------

@mcp.tool()
def compile_program(program_path: str, model: str = "", out: str = "") -> dict:
    """Compila y valida un programa WSP-Lang (.wspl) con el motor 1.0.0.
    Genera el plan estructurado y el manifiesto de ejecución."""
    args = [ENGINE, program_path, "--plan"]
    if model:
        args += ["--model", model]
    if out:
        args += ["--out", out]
    return _run(*args)


@mcp.tool()
def check_program(program_path: str, model: str = "") -> dict:
    """Valida sintaxis, presupuestos y fronteras de seguridad SIN ejecutar nada.
    Úsalo antes de compile_program o run_program."""
    args = [ENGINE, program_path, "--check"]
    if model:
        args += ["--model", model]
    return _run(*args)


@mcp.tool()
def dry_run(program_path: str, model: str = "") -> dict:
    """Simula la ejecución del programa en memoria sin tocar el disco.
    Permite ver qué haría la intervención antes de aplicarla."""
    args = [ENGINE, program_path, "--dry-run"]
    if model:
        args += ["--model", model]
    return _run(*args)


@mcp.tool()
def run_program(program_path: str, model: str = "", out: str = "") -> dict:
    """Ejecuta el programa WSP-Lang con enforcement completo del contrato.
    Aplica la edición sobre una copia; el modelo original permanece intacto."""
    args = [ENGINE, program_path, "--run"]
    if model:
        args += ["--model", model]
    if out:
        args += ["--out", out]
    return _run(*args, timeout=3600)


@mcp.tool()
def list_programs() -> dict:
    """Lista los programas WSP-Lang disponibles en programs/ y retos/wsplang/."""
    out = {}
    for d in (DIR_PROGRAMS, DIR_RECHALLENGES, DIR_RETO_CHALLENGES):
        if d.exists():
            out[d.name] = sorted(p.name for p in d.glob("*.wspl"))
    manifests = sorted(p.name for p in DIR_RECHALLENGES.glob("*.manifest.json")) if DIR_RECHALLENGES.exists() else []
    out["_manifests"] = manifests
    out["_total"] = sum(len(v) for k, v in out.items() if not k.startswith("_"))
    return out


@mcp.tool()
def get_program_source(name: str) -> dict:
    """Devuelve el código fuente de un programa .wspl por nombre (sin extensión).
    Busca en programs/ y retos/wsplang/."""
    for d in (DIR_PROGRAMS, DIR_RECHALLENGES, DIR_RETO_CHALLENGES):
        cand = d / f"{name}.wspl"
        if cand.exists():
            return {"path": str(cand), "source": cand.read_text(encoding="utf-8")}
    return {"error": f"programa no encontrado: {name}"}


@mcp.tool()
def get_spec() -> dict:
    """Especificación WSP-Lang: tipos fundamentales, primitivas y operaciones matemáticas."""
    spec = ROOT / "WSP-LANG.md"
    if not spec.exists():
        return {"error": "WSP-LANG.md no encontrado"}
    return {"version": "1.0.0", "content": spec.read_text(encoding="utf-8")}


# ---------------- edición y evaluación ----------------

@mcp.tool()
def apply_edit(gguf: str, program: str, out: str = "") -> dict:
    """Aplica un programa de edición JSON sobre el GGUF (subtract-direction, scale-rows, etc.).
    Respeta la POLICY del motor: rechaza tensores prohibidos y params fuera de rango.
    Escribe una copia nueva; nunca sobreescribe el original."""
    args = [WSP, "edit", gguf, program]
    if out:
        args += ["-o", out]
    return _run(*args, timeout=3600)


@mcp.tool()
def serve_model(gguf: str, port: int, alias: str = "", ctx: int = 16384, ngl: int = 999, stop: bool = False) -> dict:
    """Levanta llama-server sobre un GGUF, o lo detiene si stop=True."""
    args = [WSP, "serve", gguf, "-p", str(port)]
    if alias:
        args += ["-a", alias]
    if ctx != 16384:
        args += ["-c", str(ctx)]
    if ngl != 999:
        args += ["-ngl", str(ngl)]
    if stop:
        args.append("--stop")
    return _run(*args, timeout=180)


@mcp.tool()
def eval_alias(alias: str, port: int = 8950, n: int = 10, offset: int = 0) -> dict:
    """Evalúa un alias servido con el probe de loops del rig. Consume presupuesto fwd."""
    return _run(WSP, "eval", alias, "-p", str(port), "-n", str(n), "-o", str(offset), timeout=3600)


@mcp.tool()
def compare_runs(run_a: str, run_b: str) -> dict:
    """Compara dos JSON de rig_runs sobre la métrica de loops yturnos."""
    return _run(WSP, "vs", run_a, run_b)


@mcp.tool()
def list_rig_runs() -> dict:
    """Lista los resultados de evaluación disponibles en rig_runs/."""
    if not DIR_RUNS.exists():
        return {"runs": []}
    return {"runs": sorted(p.stem for p in DIR_RUNS.glob("*.json"))}


if __name__ == "__main__":
    mcp.run(transport="stdio")