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
import hashlib
import json
import mmap
import re
import struct
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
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


def _not_gguf(path):
    """Error limpio si path no es GGUF (magic), antes de lanzar wsp.py.

    Medido 2026-12-21 (lateral MCP modelos): wsp_info sobre el
    Qwen2.5-0.5B en safetensors devolvía traceback de wsp.py
    ("GGUF magic invalid"). Los modelos reales de esta máquina son
    safetensors; para esos están model_summary/model_diff."""
    if not path:
        return None
    p = _resolve(path)
    try:
        with p.open("rb") as f:
            magic = f.read(4)
    except OSError:
        return None  # _missing ya da el error de ausencia
    if magic != b"GGUF":
        return {"ok": False,
                "error": f"no es un GGUF (magic {magic!r}): {path}",
                "hint": "para safetensors usa model_summary(path) o "
                        "model_diff(a, b); wsp_* solo lee GGUF"}
    return None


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
    return err or _not_gguf(target) or _run(WSP, "info", target)


@mcp.tool()
def wsp_tensors(gguf: str = "", pattern: str = "*") -> dict:
    """Lista tensores del GGUF que casan con el patrón glob (default '*').
    Devuelve nombre, shape, tipo y tamaño por tensor."""
    target, err = _gguf_target(gguf)
    return err or _not_gguf(target) or _run(WSP, "tensors", target, pattern)


@mcp.tool()
def wsp_stats(gguf: str, tensor: str, ev: str = "rows", k: int = 8, base: str = "") -> dict:
    """Estadísticas de un tensor: normas por filas/columnas con cuantiles p50/p90/p95/p99
    y top-k por norma. ev='rows'|'cols'. Si base se da, compara contra ese modelo."""
    err = _missing(("gguf", gguf), ("base", base)) or _not_gguf(gguf) or _not_gguf(base)
    if err:
        return err
    args = [WSP, "stats", gguf, tensor, ev, "-k", str(k)]
    if base:
        args += ["--base", base]
    return _run(*args)


@mcp.tool()
def wsp_rows(gguf: str, tensor: str, rng: str, n: int = 8, full: bool = False) -> dict:
    """Inspecciona filas concretas de un tensor. rng es 'i0' o 'i0:i1'."""
    err = _missing(("gguf", gguf)) or _not_gguf(gguf)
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
    err = _missing(("base", base), ("dist", dist)) or _not_gguf(base) or _not_gguf(dist)
    return err or _run(WSP, "delta", base, dist, tensor, "-k", str(k), "-d", d)


@mcp.tool()
def wsp_diff(a: str, b: str, tensor: str = "*", frac: float = 0.005) -> dict:
    """Compara dos GGUF y cuenta pesos modificados por tensor (umbral relativo frac)."""
    err = _missing(("a", a), ("b", b)) or _not_gguf(a) or _not_gguf(b)
    return err or _run(WSP, "diff", a, b, tensor, "-frac", str(frac))


@mcp.tool()
def wsp_sha(gguf: str) -> dict:
    """SHA-256 completo de un GGUF: huella de identidad para require_sha en ediciones."""
    err = _missing(("gguf", gguf)) or _not_gguf(gguf)
    return err or _run(WSP, "sha", gguf)


# ---------------- revisión de modelos (safetensors y GGUF) ----------------
# Lateral MCP modelos 2026-12-21: los modelos reales de esta máquina
# (Qwen2.5-0.5B y su copia perturbada, nanowsp3) son safetensors y las
# herramientas wsp_* solo leen GGUF: no había forma de revisarlos por el
# MCP. Estas dos herramientas leen en el propio servidor, sin subproceso
# y sin consumir presupuesto del journal, y devuelven patrones medidos
# (normas por capa y componente, tensores idénticos, normas uniformes),
# no solo la lista de tensores.

_ST_DTYPES = {  # dtype safetensors -> (numpy dtype, conversión a float32)
    "BF16": ("<u2", lambda a: (a.astype("<u4") << 16).view("<f4")),
    "F16": ("<f2", lambda a: a.astype("float32")),
    "F32": ("<f4", lambda a: a.astype("float32")),
    "F64": ("<f8", lambda a: a.astype("float32")),
}


def _safetensors_index(path):
    """(ficheros, {nombre: (fichero, dtype, shape, ini, fin)}) de un
    .safetensors, un directorio con model.safetensors, o un índice
    model.safetensors.index.json con shards. None si no es safetensors."""
    p = _resolve(path)
    if p.is_dir():
        idx = p / "model.safetensors.index.json"
        single = p / "model.safetensors"
        if idx.exists():
            p = idx
        elif single.exists():
            p = single
        else:
            return None
    if p.name.endswith(".index.json"):
        try:
            weight_map = json.loads(p.read_text(encoding="utf-8"))["weight_map"]
        except Exception:
            return None
        files = sorted({p.parent / f for f in weight_map.values()})
        tensors = {}
        for f in files:
            sub = _safetensors_index(str(f))
            if sub:
                tensors.update(sub[1])
        return files, tensors
    if p.suffix != ".safetensors" or not p.exists():
        return None
    with p.open("rb") as fh:
        head = fh.read(8)
        if len(head) < 8:
            return None
        (hlen,) = struct.unpack("<Q", head)
        try:
            header = json.loads(fh.read(hlen))
        except Exception:
            return None
    base = 8 + hlen
    tensors = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        ini, fin = meta["data_offsets"]
        tensors[name] = (p, meta["dtype"], list(meta["shape"]),
                         base + ini, base + fin)
    return [p], tensors


def _tensor_floats(entry, np, chunk=1 << 22):
    """Genera trozos float32 de un tensor safetensors vía mmap."""
    fpath, dtype, _shape, ini, fin = entry
    np_dtype, conv = _ST_DTYPES[dtype]
    itemsize = np.dtype(np_dtype).itemsize
    with fpath.open("rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            pos = ini
            while pos < fin:
                step = min(chunk * itemsize, fin - pos)
                step -= step % itemsize
                yield conv(np.frombuffer(mm[pos:pos + step], dtype=np_dtype))
                pos += step
        finally:
            mm.close()


def _tensor_stats(entry, np):
    """norma, media, std, maxabs y hash de bytes de un tensor."""
    n = 0
    total = sq = 0.0
    maxabs = 0.0
    digest = hashlib.sha1()
    fpath, _dt, _sh, ini, fin = entry
    with fpath.open("rb") as fh:
        fh.seek(ini)
        left = fin - ini
        while left > 0:
            block = fh.read(min(1 << 20, left))
            if not block:
                break
            digest.update(block)
            left -= len(block)
    for x in _tensor_floats(entry, np):
        xf = x.astype("float64")
        n += x.size
        total += float(xf.sum())
        sq += float((xf * xf).sum())
        if x.size:
            maxabs = max(maxabs, float(np.abs(x).max()))
    mean = total / n if n else 0.0
    var = sq / n - mean * mean if n else 0.0
    return {"n": n, "norm": round(sq ** 0.5, 4), "mean": mean,
            "std": var ** 0.5 if var > 0 else 0.0,
            "maxabs": round(maxabs, 4), "sha1": digest.hexdigest()[:12]}


def _model_tensors(path):
    """Índice safetensors o error legible. GGUF se resume aparte."""
    err = _missing(("path", path))
    if err:
        return None, err
    index = _safetensors_index(path)
    if index is None:
        return None, {"ok": False,
                      "error": f"no es safetensors ni directorio con "
                               f"model.safetensors: {path}",
                      "hint": "para GGUF usa wsp_info/wsp_tensors; "
                              "model_summary también acepta .gguf"}
    return index, None


@mcp.tool()
def model_summary(path: str) -> dict:
    """Revisa un modelo safetensors (fichero, directorio HF o índice con
    shards) o GGUF: tensores, parámetros, dtypes, config si hay, normas
    por capa y componente, y patrones medidos (tensores idénticos byte a
    byte, grupos con la misma norma, crecimiento de norma con la capa,
    mayores maxabs). Solo lee, en el servidor: no consume presupuesto.
    Es la herramienta para revisar los modelos que wsp_* no puede leer."""
    p = _resolve(path)
    if p.suffix == ".gguf" or (p.is_file() and _not_gguf(path) is None
                               and p.suffix not in (".safetensors", ".json")):
        err = _missing(("path", path)) or _not_gguf(path)
        if err:
            return err
        info = _run(WSP, "info", path)
        tensors = _run(WSP, "tensors", path, "*")
        return {"ok": bool(info.get("ok")), "format": "gguf", "path": path,
                "info": info.get("output", info.get("error", "")),
                "tensors_output": tensors.get("output", "")[:4000]}
    index, err = _model_tensors(path)
    if err:
        return err
    try:
        import numpy as np
    except ImportError:
        return {"ok": False, "error": "numpy no disponible en el python del servidor"}
    files, tensors = index
    stats = {}
    for name, entry in tensors.items():
        if entry[1] not in _ST_DTYPES:
            continue
        stats[name] = {**_tensor_stats(entry, np),
                       "dtype": entry[1], "shape": entry[2]}
    total = sum(s["n"] for s in stats.values())
    components = {}
    layer_norms = defaultdict(dict)
    for name, s in stats.items():
        m = re.match(r"(?:model\.)?layers\.(\d+)\.(.+)", name)
        comp = m.group(2) if m else name
        c = components.setdefault(comp, {"params": 0, "energy": 0.0, "tensors": 0})
        c["params"] += s["n"]
        c["energy"] += s["norm"] ** 2
        c["tensors"] += 1
        if m:
            layer_norms[comp][int(m.group(1))] = s["norm"]
    for c in components.values():
        c["params_share"] = round(c["params"] / total, 4) if total else 0.0
        c["energy"] = round(c["energy"], 1)
    patterns = []
    by_hash = defaultdict(list)
    for name, s in stats.items():
        by_hash[s["sha1"]].append(name)
    identical = [sorted(v) for v in by_hash.values() if len(v) > 1]
    if identical:
        patterns.append(f"{sum(len(g) for g in identical)} tensores idénticos "
                        f"byte a byte en {len(identical)} grupo(s)")
    norm_groups = Counter(round(s["norm"], 3) for s in stats.values())
    uniform = [(n, c) for n, c in norm_groups.most_common() if c >= 3 and n > 0]
    if uniform:
        patterns.append("normas uniformes: " + ", ".join(
            f"{c} tensores con norma {n}" for n, c in uniform[:3]))
    for comp, per_layer in sorted(layer_norms.items()):
        if len(per_layer) >= 4:
            first, last = per_layer[min(per_layer)], per_layer[max(per_layer)]
            if first > 0 and (last / first >= 2 or last / first <= 0.5):
                patterns.append(f"{comp}: norma capa {min(per_layer)}={first} -> "
                                f"capa {max(per_layer)}={last} "
                                f"(x{last / first:.2f} con la profundidad)")
    config = {}
    cfg_path = p / "config.json" if p.is_dir() else p.parent / "config.json"
    if cfg_path.exists():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            config = {k: raw[k] for k in
                      ("architectures", "model_type", "hidden_size",
                       "num_hidden_layers", "num_attention_heads",
                       "num_key_value_heads", "intermediate_size",
                       "vocab_size", "tie_word_embeddings")
                      if k in raw}
        except Exception:
            config = {}
    return {"ok": True, "format": "safetensors", "path": path,
            "files": [str(f) for f in files],
            "tensors_total": len(stats), "params_total": total,
            "dtypes": dict(Counter(s["dtype"] for s in stats.values())),
            "config": config,
            "components": dict(sorted(components.items(),
                                      key=lambda kv: -kv[1]["params"])),
            "layer_norms": {comp: [per_layer[i] for i in sorted(per_layer)]
                            for comp, per_layer in sorted(layer_norms.items())},
            "top_maxabs": [{"tensor": name, "maxabs": s["maxabs"],
                            "norm": s["norm"]}
                           for name, s in sorted(stats.items(),
                                                 key=lambda kv: -kv[1]["maxabs"])[:10]],
            "identical_tensors": identical[:10],
            "patterns": patterns}


@mcp.tool()
def model_diff(a: str, b: str) -> dict:
    """Compara dos modelos safetensors tensor a tensor: cuáles cambian,
    cuántas entradas, norma relativa del delta y maxabs. Localiza una
    edición o perturbación sin cargar el modelo entero. Solo lee; no
    consume presupuesto. Para GGUF está wsp_diff."""
    idx_a, err = _model_tensors(a)
    if err:
        return err
    idx_b, err = _model_tensors(b)
    if err:
        return err
    try:
        import numpy as np
    except ImportError:
        return {"ok": False, "error": "numpy no disponible en el python del servidor"}
    tensors_a, tensors_b = idx_a[1], idx_b[1]
    changed = []
    for name in sorted(set(tensors_a) & set(tensors_b)):
        ea, eb = tensors_a[name], tensors_b[name]
        if ea[1] not in _ST_DTYPES or eb[1] not in _ST_DTYPES:
            continue
        n = changed_n = 0
        delta_sq = base_sq = 0.0
        maxabs = 0.0
        for xa, xb in zip(_tensor_floats(ea, np), _tensor_floats(eb, np)):
            m = min(xa.size, xb.size)
            d = xb[:m].astype("float64") - xa[:m].astype("float64")
            n += m
            changed_n += int((d != 0).sum())
            delta_sq += float((d * d).sum())
            base_sq += float((xa[:m].astype("float64") ** 2).sum())
            if m:
                maxabs = max(maxabs, float(np.abs(d).max()))
        if changed_n:
            changed.append({"tensor": name, "changed": changed_n, "n": n,
                            "rel_norm": round((delta_sq / base_sq) ** 0.5, 6)
                            if base_sq else None,
                            "maxabs": round(maxabs, 6)})
    return {"ok": True, "a": a, "b": b,
            "tensors_compared": len(set(tensors_a) & set(tensors_b)),
            "only_in_a": sorted(set(tensors_a) - set(tensors_b))[:20],
            "only_in_b": sorted(set(tensors_b) - set(tensors_a))[:20],
            "changed_total": len(changed),
            "changed": sorted(changed, key=lambda c: -(c["rel_norm"] or 0))[:50]}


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


def _last_spec_note() -> str:
    """Última nota §9.N existente en la spec 0.7.

    Ronda 154: las pistas de get_spec nombraban 9.114,
    ya vieja; la pista debe seguir a la última nota.
    """
    spec07 = ROOT / "docs" / "wsplang_0.7_spec.md"
    if spec07.exists():
        notes = re.findall(r"^### (9\.\d+) ",
                           spec07.read_text(
                               encoding="utf-8",
                               errors="replace"),
                           flags=re.M)
        if notes:
            return notes[-1]
    return "9.114"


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
                          f"get_spec(section='{_last_spec_note()}') o "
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
                    "hint": f"get_spec(section='{_last_spec_note()}') o "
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
    # Error acotado (ronda 153): pedir la nota siguiente, aún no
    # escrita, devolvía el índice entero de la spec 0.7 (8.793
    # bytes por stdio). Basta el total, las últimas secciones y,
    # si se pidió una nota 9.N, la última nota que sí existe.
    titles = [s["section"] for s in index]
    result = {"ok": False,
              "error": f"sección no encontrada: {section}",
              "doc": doc_key, "path": path,
              "sections_total": len(titles),
              "last_sections": titles[-5:],
              "hint": "las notas §9.N viven en la spec 0.7: "
                      f"get_spec(section='{_last_spec_note()}') o "
                      "get_spec(doc='0.7')"}
    m = re.fullmatch(r"9\.(\d+)", wanted)
    if m:
        notes = [(int(t.split(" ")[0].split(".")[1]), t)
                 for t in titles
                 if re.match(r"9\.\d+ ", t)]
        before = [t for n, t in notes if n < int(m.group(1))]
        if before:
            result["previous_note"] = before[-1]
    return result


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
    ("controles_sin_clase", ("sin_clase",),
     "control sin_clase"),
    ("controles_clase_revuelta", ("clase_revuelta",),
     "control clase_revuelta"),
    ("controles_pieza_apagada", ("pieza_apagada",),
     "control pieza_apagada"),
    ("base", ("base",),
     "base apagada que reproduce la ronda anterior"),
    ("base_cifra", ("cifra a cifra",),
     "base apagada que reproduce cifra a cifra"),
    ("veredicto", ("veredicto", "negativ", "positiv"),
     "veredicto honesto bajo la puerta"),
    ("mcp", ("mcp",),
     "uso y mejora del MCP en la ronda (instrucción de Antonio)"),
    ("sin_push", ("sin commit ni push", "sin push", "no push"),
     "sin commit ni push por el agente de ronda"),
    ("exclusion", ("nanowsp_key",),
     "excluir data/nanowsp_key.npz del push"),
    ("humo", ("humo", "smoke"),
     "humo previo declarado, sin puerta medida"),
    ("riesgos", ("riesgo",),
     "riesgos declarados antes de medir"),
    ("suite", ("suite",),
     "suite completa"),
    ("ruff", ("ruff",),
     "ruff limpio"),
    ("nota_spec", ("9.", "spec 0.7"),
     "nota fechada en spec 0.7 (§9.N)"),
    ("nota_wsp", ("wsp-lang.md",),
     "entrada en WSP-LANG.md preservando el histórico"),
    ("head_remoto", ("head remoto", "ls-remote"),
     "HEAD remoto verificado al empezar y al cerrar"),
    ("tests_nuevos", ("tests nuevos",),
     "tests nuevos de la ronda"),
    ("diff_check", ("diff --check",),
     "git diff --check limpio"),
    ("fresh", ("fresh",),
     "brazo fresh junto al heredero en la puerta"),
    ("bytes", ("4096",),
     "presupuesto de bytes entrenados ≤ 4096"),
    ("nivel_5", ("nivel 5",),
     "nivel 5 ≥ 90 comidas en la puerta"),
    ("deriva_larga", ("deriva larga", "350-650", "350–650"),
     "deriva larga 350-650 heredero y fresh en la puerta"),
    ("invertido", ("invertido",),
     "mundo invertido cruza entero"),
    ("puerta_77", ("puerta de la 77", "puerta 77"),
     "puerta de la 77 entera como no-regresión"),
    ("herencia", ("herencia",),
     "herencia entera valor200/comidas200/dolores200"),
    ("nivel_4", ("nivel 4",),
     "nivel 4 ≥ 100 comidas en la puerta"),
    ("clase_x_lado", ("clase x lado", "clase×lado"),
     "mundo clase x lado heredero en la puerta"),
    ("ley_cambiante", ("ley cambiante",),
     "mundo ley cambiante heredero y fresh en la puerta"),
    ("dos_veces", ("dos veces",),
     "mundo ley que cambia dos veces heredero y fresh"),
    ("deriva_vieja", ("deriva vieja", "400-600", "400–600"),
     "deriva vieja 400-600 heredero y fresh en la puerta"),
    ("bayas", ("bayas",),
     "mundo de bayas supervivencia en la puerta"),
    ("base107", ("base107",),
     "base107 que reproduce la ronda 107 cifra a cifra"),
    ("nace_invertida", ("nace invertida",),
     "ley que nace invertida heredero y fresh"),
    ("gradiente", ("gradiente solo",),
     "control gradiente solo"),
    ("dosis", ("dosis",),
     "dosis contada de la pieza"),
    ("sin_op_bytes", ("sin op nuevo",),
     "sin op nuevo y sin bytes nuevos"),
    ("clases_intactas", ("clases anteriores",),
     "clases anteriores intactas"),
    ("supervivencia_90", ("≥ 90", "≥90", ">= 90", ">=90"),
     "umbral supervivencia ≥ 90 % en la puerta"),
    ("comidas_60", ("≥ 60", "≥60", ">= 60", ">=60"),
     "umbral comidas ≥ 60 en la puerta"),
    ("dolores_10", ("≤ 10", "≤10", "<= 10", "<=10"),
     "umbral dolores ≤ 10 en la puerta"),
    ("semillas_60", ("60 semillas",),
     "protocolo de 60 semillas en la puerta"),
    ("latidos_1000", ("1000 latidos",),
     "1000 latidos por mundo en la puerta"),
    ("nivel_4_100", ("nivel 4 ≥ 100", "nivel 4 >= 100"),
     "umbral nivel 4 ≥ 100 comidas en la puerta"),
)


_LATERAL_PLAN_CHECKS = (
    ("puerta", ("puerta", "gate"),
     "puerta declarada antes de medir"),
    ("controles", ("control",),
     "controles declarados (revuelta/apagada/sin memoria o equivalentes)"),
    ("control_revuelto", ("revuelt", "shuffled"),
     "control revuelto que no debe cruzar"),
    ("bytes", ("4096", "presupuesto de bytes", "igual bytes"),
     "presupuesto de bytes a igual coste"),
    ("riesgos", ("riesgo",),
     "riesgos declarados antes de medir"),
    ("parada", ("parada", "se descarta", "descartado si"),
     "parada declarada si no cruza"),
    ("veredicto", ("veredicto", "negativ", "positiv", "parcial"),
     "veredicto honesto bajo la puerta"),
    ("mcp", ("mcp",),
     "uso y mejora del MCP (instrucción de Antonio)"),
    ("sin_push", ("sin commit ni push", "sin push", "no push"),
     "sin commit ni push por el agente lateral"),
    ("nada_encolado", ("nada encolado", "no encolado", "sin encolar"),
     "nada encolado a la cadena; la cadena elige"),
    ("sin_tocar_cadena", ("sin tocar la ronda", "sin tocar la cadena",
                          "no tocar la cadena"),
     "sin tocar la ronda en curso ni la cadena"),
)


@mcp.tool()
def validate_plan(text: str, kind: str = "round") -> dict:
    """Comprueba que un PLAN de ronda declara lo que la cadena exige antes
    de medir: puerta, controles, base que reproduce, veredicto honesto,
    uso del MCP, sin commit ni push, exclusión de nanowsp_key, humo
    previo, riesgos, suite completa, ruff limpio, nota fechada en
    spec 0.7, entrada en WSP-LANG.md, HEAD remoto verificado al
    empezar y al cerrar, tests nuevos, git diff --check limpio,
    brazo fresh, presupuesto de bytes 4096, nivel 5,
    deriva larga, invertido, puerta de la 77, herencia,
    nivel 4, clase x lado, ley cambiante, dos veces,
    deriva vieja, bayas, base107, ley que nace invertida,
    gradiente solo, dosis contada, sin op nuevo y sin bytes
    nuevos, clases anteriores intactas y los umbrales
    numericos de la puerta (supervivencia ≥ 90 %,
    comidas ≥ 60, dolores ≤ 10), el protocolo
    (60 semillas, 1000 latidos por mundo) y el
    umbral nivel 4 ≥ 100
    (cada una por separado: decir «spec» o «ruff» a secas ya no
    basta para darlas por declaradas, ni «controles» o «base» a
    secas: los tres controles sin_clase/clase_revuelta/
    pieza_apagada y la reproducción cifra a cifra se exigen uno
    a uno, ronda 157; HEAD remoto, tests nuevos y diff --check
    se exigen desde la ronda 158, que el plan los declaraba y
    validate_plan no los comprobaba; fresh y bytes 4096 desde
    la ronda 159, por la misma razón; nivel 5, deriva larga,
    invertido y puerta de la 77 desde la ronda 160, que la
    puerta los declara siempre y validate_plan no los
    comprobaba; herencia, nivel 4, clase x lado, ley
    cambiante, dos veces y deriva vieja desde la ronda 161,
    por la misma razón: la puerta entera los declara y
    validate_plan solo miraba el frente; bayas, base107 y
    ley que nace invertida desde la ronda 162, idem; y
    desde la misma ronda el texto se normaliza en blanco
    antes de buscar, porque el plan real declaraba «ley
    que nace / invertida» a caballo de dos lineas y la
    aguja literal no lo veia; gradiente solo, dosis
    contada, sin op nuevo y clases anteriores intactas
    desde la ronda 163, que el plan los declaraba siempre
    y validate_plan no los comprobaba; y desde la ronda
    164 los umbrales numericos supervivencia ≥ 90 %,
    comidas ≥ 60 y dolores ≤ 10, que la puerta declara
    siempre y validate_plan solo comprobaba que la
    puerta se declaraba, no con que numeros; y desde
    la ronda 165 el protocolo 60 semillas y 1000
    latidos por mundo y el umbral nivel 4 ≥ 100, que
    el plan declara siempre y validate_plan tampoco
    comprobaba).
    Es una comprobación de presencia, no de calidad: dice qué falta, no si
    la puerta está bien elegida. Solo lee el texto; no consume presupuesto.
    Con kind="lateral" exige solo el núcleo común de un plan lateral
    (puerta, controles con revuelto, presupuesto de bytes, riesgos,
    parada declarada, veredicto, MCP, sin commit ni push, nada
    encolado y sin tocar la cadena) y no las cláusulas de la puerta
    de la cadena: cinco laterales seguidas (FWEM, diario, Loch,
    copia, copia con acuerdo, 2026-12-22) revelaron que un plan
    lateral completo salía inválido con 26-38 comprobaciones de
    cadena ausentes, porque validate_plan no distinguía plan de
    ronda de plan lateral (ronda 166)."""
    if kind not in ("round", "lateral"):
        return {"ok": False, "valid": False, "missing": [],
                "error": f"kind no válido: {kind!r} (round|lateral)"}
    checks = _PLAN_CHECKS if kind == "round" else _LATERAL_PLAN_CHECKS
    if not text.strip():
        return {"ok": False, "valid": False, "kind": kind,
                "missing": [c[0] for c in checks],
                "error": "texto vacío"}
    # Los planes se parten en lineas de ~60 columnas: una
    # frase declarada a caballo de dos lineas («ley que nace
    # / invertida», ronda 162) sigue estando declarada.
    low = " ".join(text.lower().split())
    present = [name for name, needles, _ in checks
               if any(" ".join(n.split()) in low
                      for n in needles)]
    missing = [{"check": name, "needs": needs}
               for name, needles, needs in checks if name not in present]
    return {"ok": not missing, "valid": not missing, "kind": kind,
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
