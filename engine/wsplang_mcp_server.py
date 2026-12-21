"""Servidor MCP para WSP-Lang 1.0.0 (stdio; opencode lo lanza).

Expone el ciclo completo de investigación: inspección de pesos, compilación
de programas .wspl, edición de espacio de pesos con política de seguridad,
evaluación y registro de experimentos.

Contrato de respuesta (2026-12-20, lateral MCP): toda herramienta devuelve
un dict con ``ok`` (bool). Si el subproceso emite JSON, sus claves se mezclan
en el dict; si emite texto, va en ``output`` acotado con ``truncated`` y
``output_bytes`` (antes: cola de 2000 caracteres en ``raw``, que perdía la
cabeza de wsp_tensors/wsp_diff, o traceback truncado en ``error``). En fallo,
``error`` es una línea legible y ``returncode``/``stderr_tail`` dan el detalle.
Las rutas de entrada se comprueban ANTES de lanzar el subproceso: un fichero
ausente ya no consume presupuesto del journal ni devuelve un traceback.
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("wsplang")
ROOT = Path(__file__).resolve().parent.parent
ENGINE = str(ROOT / "engine" / "wsplang.py")
WSP = str(ROOT / "wsp.py")
DIR_PROGRAMS = ROOT / "programs"
DIR_RECHALLENGES = ROOT / "retos" / "wsplang"
DIR_RETO_CHALLENGES = ROOT / "challenges"
DIR_MANIFESTS = ROOT / "challenges" / "wsplang"
DIR_SERVED = ROOT / "servidos"
DIR_RUNS = ROOT / "rig_runs"
DIR_JOURNAL = ROOT / "journal"
DEFAULT_GGUF = ROOT / "hf_cache" / "mimo-gguf" / "MiMo-V2.6-Distill-Qwen-9B-Q6_K.gguf"
PROGRAM_DIRS = (DIR_PROGRAMS, DIR_RECHALLENGES, DIR_RETO_CHALLENGES)
MANIFEST_DIRS = (DIR_MANIFESTS, DIR_RECHALLENGES, DIR_PROGRAMS)
# Espejo de wsp.BUDGET; budget_status lee el journal sin journalizar
# (wsp.py budget se cuenta a sí mismo como read: medir costaba presupuesto).
BUDGET = {"read": 200, "write": 20, "fwd": 6}
OUTPUT_LIMIT = 8000


def _bounded(text, limit=OUTPUT_LIMIT):
    """Acota texto conservando cabeza y cola; devuelve (texto, truncado)."""
    if len(text) <= limit:
        return text, False
    half = limit // 2
    return text[:half] + "\n...[truncado]...\n" + text[-half:], True


def _last_line(text):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1][:500] if lines else ""


def _run(script, *args, timeout=1800):
    """Ejecuta un script del repo y devuelve su salida como dict estructurado."""
    try:
        p = subprocess.run(
            [sys.executable, script, *args],
            capture_output=True, text=True, timeout=timeout,
            cwd=ROOT, stdin=subprocess.DEVNULL
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout tras {timeout}s: {Path(script).name} {' '.join(args)}",
                "returncode": None}
    except OSError as e:
        return {"ok": False, "error": f"no se pudo ejecutar {Path(script).name}: {e}",
                "returncode": None}
    ok = p.returncode == 0
    out = {"ok": ok, "returncode": p.returncode}
    stdout = p.stdout.strip()
    parsed = None
    if stdout:
        try:
            parsed = json.loads(stdout)
        except Exception:
            parsed = None
    if isinstance(parsed, dict):
        out.update(parsed)
        out["ok"] = ok and parsed.get("ok", True) is not False
    elif parsed is not None:
        out["result"] = parsed
    elif stdout:
        text, truncated = _bounded(p.stdout)
        out["output"] = text
        out["output_bytes"] = len(p.stdout.encode("utf-8"))
        out["truncated"] = truncated
        out["raw"] = text  # compatibilidad con clientes que leían raw
    if not ok:
        detail = _last_line(p.stderr) or _last_line(p.stdout)
        out["error"] = detail or f"{Path(script).name} salió con código {p.returncode}"
        if p.stderr.strip():
            tail, _ = _bounded(p.stderr.strip(), 2000)
            out["stderr_tail"] = tail
    return out


def _resolve(path):
    """Ruta absoluta: relativa se interpreta desde la raíz del repo."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _missing(*named_paths):
    """Primer (nombre, ruta) que no existe, como dict de error; None si todo existe."""
    for name, path in named_paths:
        if path and not _resolve(path).exists():
            return {"ok": False, "error": f"{name} no existe: {path}",
                    "hint": "ruta relativa a la raíz del repo o absoluta; "
                            "sin lanzar el subproceso no se consume presupuesto"}
    return None


def _gguf_target(gguf):
    """GGUF pedido o el default; error claro si el default no está en esta máquina."""
    if gguf:
        return gguf, _missing(("gguf", gguf))
    if not DEFAULT_GGUF.exists():
        return "", {"ok": False,
                    "error": f"GGUF por defecto no presente en esta máquina: {DEFAULT_GGUF}",
                    "hint": "pasa gguf=<ruta> explícito (p. ej. data/loop_control_vector.gguf)"}
    return str(DEFAULT_GGUF), None


def _confined(name, dirs, suffix):
    """Busca name+suffix solo dentro de dirs; sin path traversal fuera de ellos."""
    stem = Path(name).name
    for suf in (suffix, ".wspl", ".manifest.json"):
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
    if not stem or stem in (".", ".."):
        return None
    for d in dirs:
        cand = (d / f"{stem}{suffix}").resolve()
        if cand.parent == d.resolve() and cand.exists():
            return cand
    return None


# ---------------- inspección de pesos ----------------

@mcp.tool()
def wsp_info(gguf: str = "") -> dict:
    """Metadatos del modelo GGUF: arquitectura, nº de tensores, tipos de cuantización."""
    target, err = _gguf_target(gguf)
    return err or _run(WSP, "info", target)


@mcp.tool()
def wsp_tensors(gguf: str = "", pattern: str = "*") -> dict:
    """Lista tensores del GGUF que casan con el patrón glob (default '*').
    Devuelve nombre, shape, tipo y tamaño por tensor."""
    target, err = _gguf_target(gguf)
    return err or _run(WSP, "tensors", target, pattern)


@mcp.tool()
def wsp_stats(gguf: str, tensor: str, ev: str = "rows", k: int = 8, base: str = "") -> dict:
    """Estadísticas de un tensor: normas por filas/columnas con cuantiles p50/p90/p95/p99
    y top-k por norma. ev='rows'|'cols'. Si base se da, compara contra ese modelo."""
    err = _missing(("gguf", gguf), ("base", base))
    if err:
        return err
    args = [WSP, "stats", gguf, tensor, ev, "-k", str(k)]
    if base:
        args += ["--base", base]
    return _run(*args)


@mcp.tool()
def wsp_rows(gguf: str, tensor: str, rng: str, n: int = 8, full: bool = False) -> dict:
    """Inspecciona filas concretas de un tensor. rng es 'i0' o 'i0:i1'."""
    err = _missing(("gguf", gguf))
    if err:
        return err
    args = [WSP, "rows", gguf, tensor, rng, "-n", str(n)]
    if full:
        args.append("-full")
    return _run(*args)


@mcp.tool()
def wsp_delta(base: str, dist: str, tensor: str, k: int = 10, d: str = "rows") -> dict:
    """Delta relativo entre dos modelos sobre un tensor: cuantiles de drift y top-k filas
    más alteradas. Es la herramienta de localización de E1-E5."""
    err = _missing(("base", base), ("dist", dist))
    return err or _run(WSP, "delta", base, dist, tensor, "-k", str(k), "-d", d)


@mcp.tool()
def wsp_diff(a: str, b: str, tensor: str = "*", frac: float = 0.005) -> dict:
    """Compara dos GGUF y cuenta pesos modificados por tensor (umbral relativo frac)."""
    err = _missing(("a", a), ("b", b))
    return err or _run(WSP, "diff", a, b, tensor, "-frac", str(frac))


@mcp.tool()
def wsp_sha(gguf: str) -> dict:
    """SHA-256 completo de un GGUF: huella de identidad para require_sha en ediciones."""
    err = _missing(("gguf", gguf))
    return err or _run(WSP, "sha", gguf)


# ---------------- presupuesto ----------------

@mcp.tool()
def budget_status() -> dict:
    """Consumo del journal frente a los límites (read<=200, write<=20, fwd<=6).
    Lee journal/journal.jsonl directamente: consultar NO consume presupuesto
    (wsp.py budget se journalizaba a sí mismo como read)."""
    counts = {"read": 0, "write": 0, "fwd": 0}
    journal = DIR_JOURNAL / "journal.jsonl"
    if journal.exists():
        for line in journal.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                kind = json.loads(line).get("kind")
            except Exception:
                continue
            if kind in counts:
                counts[kind] += 1
    return {"ok": True, "journal": str(journal),
            "counts": counts, "limits": dict(BUDGET),
            "remaining": {k: BUDGET[k] - counts[k] for k in BUDGET},
            "over_limit": [k for k in BUDGET if counts[k] >= BUDGET[k]]}


# ---------------- compilación WSP-Lang ----------------

def _program_args(program_path, flag, model="", out=""):
    args = [ENGINE, program_path, flag]
    if model:
        args += ["--model", model]
    if out:
        args += ["--out", out]
    return args


@mcp.tool()
def compile_program(program_path: str, model: str = "", out: str = "") -> dict:
    """Compila y valida un programa WSP-Lang (.wspl) con el motor 1.0.0.
    Genera el plan estructurado y el manifiesto de ejecución."""
    err = _missing(("program_path", program_path), ("model", model))
    return err or _run(*_program_args(program_path, "--plan", model, out))


@mcp.tool()
def check_program(program_path: str, model: str = "") -> dict:
    """Valida sintaxis, presupuestos y fronteras de seguridad SIN ejecutar nada.
    Úsalo antes de compile_program o run_program. ok=True solo si pasa."""
    err = _missing(("program_path", program_path), ("model", model))
    if err:
        return err
    res = _run(*_program_args(program_path, "--check", model))
    res["valid"] = bool(res.get("ok"))
    return res


@mcp.tool()
def validate_syntax(text: str, model: str = "") -> dict:
    """Valida sintaxis WSP-Lang desde texto, sin fichero en el repo.
    Devuelve valid y la lista de errores del motor (--check sobre un temporal)."""
    if not text.strip():
        return {"ok": False, "valid": False, "errors": ["texto vacío"]}
    err = _missing(("model", model))
    if err:
        return {**err, "valid": False, "errors": [err["error"]]}
    with tempfile.NamedTemporaryFile("w", suffix=".wspl", encoding="utf-8",
                                     delete=False) as f:
        f.write(text)
        tmp = f.name
    try:
        res = _run(*_program_args(tmp, "--check", model))
    finally:
        Path(tmp).unlink(missing_ok=True)
    output = res.get("output", "")
    errors = [ln.strip().lstrip("* ").strip() for ln in output.splitlines()
              if ln.strip().startswith("*")]
    return {"ok": bool(res.get("ok")), "valid": bool(res.get("ok")),
            "errors": errors, "output": output,
            **({"error": res["error"]} if res.get("error") else {})}


@mcp.tool()
def dry_run(program_path: str, model: str = "") -> dict:
    """Simula la ejecución del programa en memoria sin tocar el disco.
    Permite ver qué haría la intervención antes de aplicarla."""
    err = _missing(("program_path", program_path), ("model", model))
    return err or _run(*_program_args(program_path, "--dry-run", model))


@mcp.tool()
def run_program(program_path: str, model: str = "", out: str = "") -> dict:
    """Ejecuta el programa WSP-Lang con enforcement completo del contrato.
    Aplica la edición sobre una copia; el modelo original permanece intacto."""
    err = _missing(("program_path", program_path), ("model", model))
    return err or _run(*_program_args(program_path, "--run", model, out), timeout=3600)


@mcp.tool()
def list_programs() -> dict:
    """Lista los programas .wspl y manifiestos disponibles, con rutas del repo.
    Los manifiestos viven en challenges/wsplang/ (antes se buscaban en
    retos/wsplang/, donde no hay ninguno: _manifests salía siempre vacío)."""
    out = {}
    total = 0
    for d in PROGRAM_DIRS:
        names = sorted(p.name for p in d.glob("*.wspl")) if d.exists() else []
        out[str(d.relative_to(ROOT))] = names
        total += len(names)
    manifests = []
    for d in MANIFEST_DIRS:
        if d.exists():
            manifests += [str(p.relative_to(ROOT)) for p in sorted(d.glob("*.manifest.json"))]
    out["_manifests"] = manifests
    out["_total"] = total
    out["ok"] = True
    return out


@mcp.tool()
def get_program_source(name: str) -> dict:
    """Devuelve el código fuente de un programa .wspl por nombre (con o sin
    extensión). Busca en programs/, retos/wsplang/ y challenges/, sin salir
    de esos directorios."""
    cand = _confined(name, PROGRAM_DIRS, ".wspl")
    if cand is None:
        return {"ok": False, "error": f"programa no encontrado: {name}",
                "searched": [str(d.relative_to(ROOT)) for d in PROGRAM_DIRS]}
    return {"ok": True, "path": str(cand.relative_to(ROOT)),
            "source": cand.read_text(encoding="utf-8")}


@mcp.tool()
def get_manifest(program_name: str) -> dict:
    """Manifiesto compilado de un programa (challenges/wsplang/*.manifest.json).
    Acepta el nombre con o sin sufijo .manifest.json."""
    cand = _confined(program_name, MANIFEST_DIRS, ".manifest.json")
    if cand is None:
        available = list_programs()["_manifests"]
        return {"ok": False, "error": f"manifiesto no encontrado: {program_name}",
                "searched": [str(d.relative_to(ROOT)) for d in MANIFEST_DIRS],
                "available_count": len(available),
                "available_sample": available[:10]}
    try:
        manifest = json.loads(cand.read_text(encoding="utf-8"))
    except Exception as e:
        return {"ok": False, "error": f"manifiesto ilegible {cand.name}: {e}"}
    return {"ok": True, "path": str(cand.relative_to(ROOT)), "manifest": manifest}


@mcp.tool()
def get_spec(section: str = "", full: bool = False,
             doc: str = "") -> dict:
    """Especificación WSP-Lang por secciones, sin volcar documentos enteros.

    Sin argumentos devuelve el índice de WSP-LANG.md (~206 KB) y un resumen
    de la spec 0.7. section='2' o un trozo del título busca en WSP-LANG.md;
    section='9.114' busca automáticamente la nota de ronda en
    docs/wsplang_0.7_spec.md (antes no la encontraba: solo indexaba
    WSP-LANG.md). doc='0.7' fuerza la spec 0.7 (sin section, índice de
    sus notas §9.N); doc='wsp-lang' fuerza WSP-LANG.md. full=True devuelve
    entero el documento elegido."""
    wanted = section.strip().lower().rstrip(".")
    doc_key = doc.strip().lower()
    if doc_key in ("0.7", "spec07", "spec-0.7", "wsplang_0.7_spec"):
        doc_key = "0.7"
    elif doc_key in ("wsp-lang", "wsplang", "main"):
        doc_key = "wsp-lang"
    elif doc_key:
        return {"ok": False,
                "error": f"doc no conocido: {doc}",
                "hint": "doc='wsp-lang' o doc='0.7'"}
    if not doc_key:
        # Las notas de ronda viven en la spec 0.7, no en WSP-LANG.md.
        doc_key = "0.7" if re.fullmatch(r"9\.\d+", wanted) \
            else "wsp-lang"
    if doc_key == "0.7":
        spec = ROOT / "docs" / "wsplang_0.7_spec.md"
        version = "0.7"
        heading = r"^#{2,3} (.+)$"
    else:
        spec = ROOT / "WSP-LANG.md"
        version = "1.0.0"
        heading = r"^## (.+)$"
    if not spec.exists():
        return {"ok": False,
                "error": f"{spec.relative_to(ROOT)} no encontrado"}
    text = spec.read_text(encoding="utf-8")
    path = str(spec.relative_to(ROOT))
    if full:
        return {"ok": True, "doc": doc_key, "path": path,
                "version": version,
                "bytes": len(text.encode("utf-8")),
                "content": text}
    heads = [(m.start(), m.group(1).strip())
             for m in re.finditer(heading, text, flags=re.M)]
    index = [{"section": title, "chars": (heads[i + 1][0] if i + 1 < len(heads)
                                          else len(text)) - pos}
             for i, (pos, title) in enumerate(heads)]
    if not section:
        result = {"ok": True, "doc": doc_key, "path": path,
                  "version": version,
                  "bytes": len(text.encode("utf-8")),
                  "sections": index,
                  "hint": "get_spec(section='2'), "
                          "get_spec(section='9.114') o "
                          "get_spec(doc='0.7')"}
        if doc_key == "wsp-lang":
            spec07 = ROOT / "docs" / "wsplang_0.7_spec.md"
            if spec07.exists():
                notes = re.findall(
                    r"^### (9\.\d+) ", spec07.read_text(
                        encoding="utf-8", errors="replace"),
                    flags=re.M)
                result["spec07"] = {
                    "path": "docs/wsplang_0.7_spec.md",
                    "notes_total": len(notes),
                    "last_note": notes[-1] if notes else None,
                    "hint": "get_spec(section='9.114') o "
                            "get_spec(doc='0.7')"}
        return result
    for i, (pos, title) in enumerate(heads):
        number = title.split(" ")[0].strip().rstrip(".")
        if wanted == number or wanted in title.lower():
            end = heads[i + 1][0] if i + 1 < len(heads) else len(text)
            body = text[pos:end]
            bounded, truncated = _bounded(body, 20000)
            return {"ok": True, "doc": doc_key, "path": path,
                    "version": version, "section": title,
                    "chars": len(body), "truncated": truncated,
                    "content": bounded}
    return {"ok": False, "error": f"sección no encontrada: {section}",
            "doc": doc_key, "path": path,
            "sections": [s["section"] for s in index],
            "hint": "las notas §9.N viven en la spec 0.7: "
                    "get_spec(section='9.114') o get_spec(doc='0.7')"}


@mcp.tool()
def server_info() -> dict:
    """Diagnóstico del servidor: raíz, directorios, GGUF por defecto y conteos.
    Para saber qué puede hacer esta máquina antes de llamar a lo demás."""
    programs = list_programs()
    return {"ok": True, "server": "wsplang", "root": str(ROOT),
            "python": sys.executable,
            "default_gguf": str(DEFAULT_GGUF),
            "default_gguf_exists": DEFAULT_GGUF.exists(),
            "programs_total": programs["_total"],
            "manifests_total": len(programs["_manifests"]),
            "rig_runs_total": len(list_rig_runs()["runs"]),
            "dirs": {str(d.relative_to(ROOT)): d.exists()
                     for d in (*PROGRAM_DIRS, DIR_MANIFESTS, DIR_RUNS, DIR_JOURNAL)}}


# ---------------- trabajo de ronda ----------------

@mcp.tool()
def round_status() -> dict:
    """Estado de la cadena de rondas según el repo: última nota §9.N de la
    spec 0.7 y último test de ronda en tests/. Un agente de ronda lo usa
    para saber el siguiente número de sección sin leer la spec entera ni
    adivinarlo. Solo lee; no consume presupuesto."""
    spec = ROOT / "docs" / "wsplang_0.7_spec.md"
    notes = []
    note_round = None
    if spec.exists():
        text = spec.read_text(encoding="utf-8", errors="replace")
        found = list(re.finditer(r"^### 9\.(\d+) (.+)$", text,
                                 flags=re.M))
        notes = [(int(m.group(1)), m.group(2).strip()) for m in found]
        if found:
            # La ronda de la última nota vive en su cuerpo
            # ("Nota (ronda N, fecha)"); sin ella no se sabe si la
            # ronda quedó a medias entre nota y test.
            block = text[found[-1].end():]
            nxt = re.search(r"^#{2,3} ", block, flags=re.M)
            if nxt:
                block = block[:nxt.start()]
            m = re.search(r"ronda (\d+)", block)
            note_round = int(m.group(1)) if m else None
    tests = []
    for p in (ROOT / "tests").glob("test_wsplang_round*.py"):
        m = re.match(r"test_wsplang_round(\d+)_", p.name)
        if m:
            tests.append((int(m.group(1)), p.name))
    if not notes and not tests:
        return {"ok": False, "error": "sin notas §9.N ni tests de ronda en el repo"}
    last_note = max(notes) if notes else None
    last_test = max(tests) if tests else None
    return {"ok": True,
            "spec_notes_total": len(notes),
            "last_spec_note": ({"section": f"9.{last_note[0]}", "title": last_note[1]}
                               if last_note else None),
            "next_spec_section": f"9.{last_note[0] + 1}" if last_note else None,
            "round_tests_total": len(tests),
            "last_round_test": ({"round": last_test[0], "file": f"tests/{last_test[1]}"}
                                if last_test else None),
            "last_note_round": note_round,
            "next_round": (max(note_round or 0,
                               last_test[0] if last_test else 0) + 1),
            "consistent": (note_round is not None and last_test
                           is not None
                           and note_round == last_test[0])}


_PLAN_CHECKS = (
    ("puerta", ("puerta", "gate"), "puerta declarada antes de medir"),
    ("controles", ("sin_clase", "clase_revuelta", "pieza_apagada", "control"),
     "controles (sin_clase/clase_revuelta/pieza_apagada o equivalente)"),
    ("base", ("base", "reproduce", "cifra a cifra"),
     "base apagada que reproduce la ronda anterior"),
    ("veredicto", ("veredicto", "negativ", "positiv"),
     "veredicto honesto bajo la puerta"),
    ("mcp", ("mcp",),
     "uso y mejora del MCP en la ronda (instrucción de Antonio)"),
    ("sin_push", ("sin commit ni push", "sin push", "no push"),
     "sin commit ni push por el agente de ronda"),
    ("exclusion", ("nanowsp_key",),
     "excluir data/nanowsp_key.npz del push"),
)


@mcp.tool()
def validate_plan(text: str) -> dict:
    """Comprueba que un PLAN de ronda declara lo que la cadena exige antes
    de medir: puerta, controles, base que reproduce, veredicto honesto,
    uso del MCP, sin commit ni push y exclusión de nanowsp_key.
    Es una comprobación de presencia, no de calidad: dice qué falta, no si
    la puerta está bien elegida. Solo lee el texto; no consume presupuesto."""
    if not text.strip():
        return {"ok": False, "valid": False, "missing": [c[0] for c in _PLAN_CHECKS],
                "error": "texto vacío"}
    low = text.lower()
    present = [name for name, needles, _ in _PLAN_CHECKS
               if any(n in low for n in needles)]
    missing = [{"check": name, "needs": needs}
               for name, needles, needs in _PLAN_CHECKS if name not in present]
    return {"ok": not missing, "valid": not missing,
            "present": present, "missing": missing,
            "chars": len(text)}


# ---------------- edición y evaluación ----------------

@mcp.tool()
def apply_edit(gguf: str, program: str, out: str = "") -> dict:
    """Aplica un programa de edición JSON sobre el GGUF (subtract-direction, scale-rows, etc.).
    Respeta la POLICY del motor: rechaza tensores prohibidos y params fuera de rango.
    Escribe una copia nueva; nunca sobreescribe el original."""
    err = _missing(("gguf", gguf), ("program", program))
    if err:
        return err
    args = [WSP, "edit", gguf, program]
    if out:
        args += ["-o", out]
    return _run(*args, timeout=3600)


@mcp.tool()
def serve_model(gguf: str, port: int, alias: str = "", ctx: int = 16384, ngl: int = 999, stop: bool = False) -> dict:
    """Levanta llama-server sobre un GGUF, o lo detiene si stop=True."""
    if not stop:
        err = _missing(("gguf", gguf))
        if err:
            return err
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
    """Evalúa un alias servido con el probe de loops del rig. Consume presupuesto fwd
    solo si evalúa: si el endpoint no responde, ok=False y no se journaliza
    (el probe sale no-cero; antes salía 0 y ok era engañoso)."""
    return _run(WSP, "eval", alias, "-p", str(port), "-n", str(n), "-o", str(offset), timeout=3600)


def _rig_stem(run):
    """Nombre de rig run desde stem, fichero o ruta rig_runs/x.json; None si no existe."""
    stem = Path(run).name
    if stem.endswith(".json"):
        stem = stem[: -len(".json")]
    return stem if (DIR_RUNS / f"{stem}.json").exists() else None


@mcp.tool()
def compare_runs(run_a: str, run_b: str) -> dict:
    """Compara dos resultados de rig_runs sobre la métrica de loops y turnos.
    Acepta stem ('b0-orig-math'), fichero o ruta ('rig_runs/b0-orig-math.json')."""
    stems = []
    for run in (run_a, run_b):
        stem = _rig_stem(run)
        if stem is None:
            return {"ok": False, "error": f"rig run no encontrado: {run}",
                    "hint": "list_rig_runs() da los stems disponibles"}
        stems.append(stem)
    return _run(WSP, "vs", *stems)


@mcp.tool()
def list_rig_runs() -> dict:
    """Lista los resultados de evaluación disponibles en rig_runs/."""
    if not DIR_RUNS.exists():
        return {"ok": True, "runs": []}
    return {"ok": True, "runs": sorted(p.stem for p in DIR_RUNS.glob("*.json"))}


if __name__ == "__main__":
    mcp.run(transport="stdio")
