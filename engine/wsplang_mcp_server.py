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
import unicodedata
import urllib.error
import urllib.request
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


def _exact_tensor(tensor):
    """Error limpio si tensor no es un nombre exacto.

    wsp_stats('*') llegaba a wsp.py y salía KeyError con traceback
    (anotado sin arreglar, 2026-12-21): stats/rows/delta leen UN
    tensor; el glob '*' es de wsp_tensors/wsp_diff."""
    if not tensor or any(c in tensor for c in "*?["):
        return {"ok": False,
                "error": f"tensor debe ser un nombre exacto, no un glob: {tensor!r}",
                "hint": "wsp_tensors(gguf, pattern) lista nombres; "
                        "wsp_diff acepta tensor='*'"}
    return None


def _clean_keyerror(res, tensor):
    """KeyError de wsp.py (tensor ausente) como error legible, sin traceback."""
    if not res.get("ok") and "KeyError" in res.get("stderr_tail", ""):
        return {"ok": False, "returncode": res.get("returncode"),
                "error": f"tensor no encontrado en el GGUF: {tensor}",
                "hint": "wsp_tensors(gguf, pattern) lista los nombres exactos"}
    return res


@mcp.tool()
def wsp_stats(gguf: str, tensor: str, ev: str = "rows", k: int = 8, base: str = "") -> dict:
    """Estadísticas de un tensor: normas por filas/columnas con cuantiles p50/p90/p95/p99
    y top-k por norma. ev='rows'|'cols'. Si base se da, compara contra ese modelo.
    tensor es un nombre exacto (no '*': eso es wsp_tensors/wsp_diff)."""
    if ev not in ("rows", "cols"):
        return {"ok": False, "error": f"ev no válido: {ev!r} (rows|cols)"}
    if k < 1:
        return {"ok": False, "error": f"k debe ser >= 1: {k}"}
    err = (_exact_tensor(tensor) or _missing(("gguf", gguf), ("base", base))
           or _not_gguf(gguf) or _not_gguf(base))
    if err:
        return err
    args = [WSP, "stats", gguf, tensor, ev, "-k", str(k)]
    if base:
        args += ["--base", base]
    return _clean_keyerror(_run(*args), tensor)


@mcp.tool()
def wsp_rows(gguf: str, tensor: str, rng: str, n: int = 8, full: bool = False) -> dict:
    """Inspecciona filas concretas de un tensor. rng es 'i0' o 'i0:i1'.
    tensor es un nombre exacto, no un glob."""
    err = _exact_tensor(tensor) or _missing(("gguf", gguf)) or _not_gguf(gguf)
    if err:
        return err
    args = [WSP, "rows", gguf, tensor, rng, "-n", str(n)]
    if full:
        args.append("-full")
    return _clean_keyerror(_run(*args), tensor)


@mcp.tool()
def wsp_delta(base: str, dist: str, tensor: str, k: int = 10, d: str = "rows") -> dict:
    """Delta relativo entre dos modelos sobre un tensor: cuantiles de drift y top-k filas
    más alteradas. Es la herramienta de localización de E1-E5.
    tensor es un nombre exacto, no un glob; d='rows'|'cols'."""
    if d not in ("rows", "cols"):
        return {"ok": False, "error": f"d no válido: {d!r} (rows|cols)"}
    if k < 1:
        return {"ok": False, "error": f"k debe ser >= 1: {k}"}
    err = (_exact_tensor(tensor) or _missing(("base", base), ("dist", dist))
           or _not_gguf(base) or _not_gguf(dist))
    return err or _clean_keyerror(
        _run(WSP, "delta", base, dist, tensor, "-k", str(k), "-d", d), tensor)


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


def _decode_floats(raw, dtype, np):
    np_dtype, conv = _ST_DTYPES[dtype]
    return conv(np.frombuffer(raw, dtype=np_dtype))


def _tensor_2d_metrics(entry, np, raw=None):
    """Spike por canal, curtosis en exceso y columnas/filas muertas
    exactas de un tensor 2D, por bloques de filas (sin cargarlo entero;
    raw solo en remoto, donde el tensor ya vino acotado por presupuesto).

    Spike con la definición de weight-xray verificada el 2026-12-22
    (lateral-xray): por eje, max|w| de cada canal dividido por la
    mediana del RMS de los canales no nulos (RMS > 1e-7), y se toma el
    mejor de los dos ejes (filas = out_channel, columnas =
    in_channel). Sin su puerta de tamaño mínimo 64: la fórmula es la
    misma y en tensores pequeños también dice algo. Curtosis en exceso
    de Fisher del tensor entero (m4/var^2 - 3). Columna muerta exacta:
    columna entera a cero (+0.0 y -0.0 cuentan igual; un NaN/Inf no es
    cero y además se cuenta aparte y entra como 0 en spike/curtosis,
    como hace weight-xray)."""
    fpath, dtype, shape, ini, _fin = entry
    rows, cols = int(shape[0]), int(shape[1])
    if rows == 0 or cols == 0:
        return None
    col_sq = np.zeros(cols, dtype="float64")
    col_max = np.zeros(cols, dtype="float64")
    col_nonzero = np.zeros(cols, dtype=bool)
    row_sq = np.zeros(rows, dtype="float64")
    row_max = np.zeros(rows, dtype="float64")
    row_nonzero = np.zeros(rows, dtype=bool)
    moments = [0.0, 0.0, 0.0, 0.0]  # sumas de x, x^2, x^3, x^4
    nonfinite = 0
    block_rows = max(1, (1 << 22) // cols)
    if raw is not None:
        blocks = [(i, _decode_floats(raw, dtype, np)
                   .reshape(rows, cols)[i:i + block_rows])
                  for i in range(0, rows, block_rows)]
        fh = mm = None
    else:
        fh = fpath.open("rb")
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        itemsize = np.dtype(_ST_DTYPES[dtype][0]).itemsize
        blocks = [(i, _decode_floats(
            mm[ini + i * cols * itemsize:
               ini + min(rows, i + block_rows) * cols * itemsize],
            dtype, np).reshape(-1, cols))
            for i in range(0, rows, block_rows)]
    try:
        for i, block in blocks:
            finite = np.isfinite(block)
            nonfinite += int(block.size - int(finite.sum()))
            nz = (block != 0) | ~finite
            col_nonzero |= nz.any(axis=0)
            row_nonzero[i:i + block.shape[0]] = nz.any(axis=1)
            clean = np.where(finite, block, np.float32(0.0)) \
                .astype("float64")
            sq = clean * clean
            col_sq += sq.sum(axis=0)
            row_sq[i:i + block.shape[0]] = sq.sum(axis=1)
            col_max = np.maximum(col_max, np.abs(clean).max(axis=0))
            row_max[i:i + block.shape[0]] = np.abs(clean).max(axis=1)
            moments[0] += float(clean.sum())
            moments[1] += float(sq.sum())
            moments[2] += float((sq * clean).sum())
            moments[3] += float((sq * sq).sum())
    finally:
        if mm is not None:
            mm.close()
            fh.close()
    n = rows * cols
    m1, m2, m3, m4 = (s / n for s in moments)
    var = m2 - m1 * m1
    if var > 1e-18:
        m4c = m4 - 4 * m1 * m3 + 6 * m1 * m1 * m2 - 3 * m1 ** 4
        kurtosis = m4c / (var * var) - 3.0
    else:
        kurtosis = 0.0
    best = {"spike_ratio": 0.0, "spike_axis": None,
            "spike_channel": None, "median_rms": 0.0}
    for axis_name, ch_sq, ch_max, length in (
            ("out_channel", row_sq, row_max, cols),
            ("in_channel", col_sq, col_max, rows)):
        ch_rms = np.sqrt(ch_sq / length)
        nz_rms = ch_rms[ch_rms > 1e-7]
        if nz_rms.size == 0:
            continue
        med = float(np.median(nz_rms))
        if med <= 1e-7:
            continue
        ratios = ch_max / med
        idx = int(np.argmax(ratios))
        if float(ratios[idx]) > best["spike_ratio"]:
            best = {"spike_ratio": round(float(ratios[idx]), 3),
                    "spike_axis": axis_name, "spike_channel": idx,
                    "median_rms": round(med, 6)}
    return {**best,
            "excess_kurtosis": round(float(kurtosis), 4),
            "dead_columns": int((~col_nonzero).sum()),
            "dead_rows": int((~row_nonzero).sum()),
            "columns": cols, "rows": rows,
            "nonfinite": nonfinite}


def _outlier_view(metrics2d):
    """Salida acotada de las métricas 2D: top-10 por spike, totales de
    columnas muertas y patrones. La usan el resumen local y el remoto."""
    outliers = [{"tensor": name, **m} for name, m in
                sorted(metrics2d.items(),
                       key=lambda kv: -kv[1]["spike_ratio"])[:10]]
    dead = [{"tensor": name, "dead_columns": m["dead_columns"],
             "columns": m["columns"]}
            for name, m in sorted(
                metrics2d.items(),
                key=lambda kv: -kv[1]["dead_columns"])
            if m["dead_columns"] > 0][:10]
    view = {"outliers": outliers,
            "dead_columns_total": sum(m["dead_columns"]
                                      for m in metrics2d.values()),
            "columns_total": sum(m["columns"]
                                 for m in metrics2d.values()),
            "tensors_with_dead_columns": dead,
            "nonfinite_total": sum(m["nonfinite"]
                                   for m in metrics2d.values())}
    patterns = []
    if outliers and outliers[0]["spike_ratio"] >= 25:
        top = outliers[0]
        patterns.append(
            f"spike por canal: {top['tensor']} "
            f"{top['spike_ratio']}x median_rms "
            f"({top['spike_axis']} {top['spike_channel']}), "
            f"curtosis en exceso {top['excess_kurtosis']}")
    if view["dead_columns_total"]:
        patterns.append(
            f"columnas muertas exactas: "
            f"{view['dead_columns_total']} de "
            f"{view['columns_total']} en tensores 2D medidos")
    return view, patterns


class _RemoteError(Exception):
    def __init__(self, message, transferred=0):
        super().__init__(message)
        self.transferred = transferred


def _http_range(url, start, end, counter):
    """GET con Range bytes=start-end (solo stdlib). Si el servidor
    ignora Range y responde 200, se cierra sin leer el cuerpo: el
    sentido es no descargar el shard entero. counter[0] acumula los
    bytes de cuerpo realmente leídos."""
    req = urllib.request.Request(url, headers={
        "Range": f"bytes={start}-{end}",
        "Accept-Encoding": "identity",
        "User-Agent": "wsplang-mcp/model_summary (range)"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            if resp.status != 206:
                raise _RemoteError(
                    f"el servidor no honra Range (HTTP {resp.status} "
                    f"en vez de 206): {url}", counter[0])
            body = resp.read(end - start + 2)
    except _RemoteError:
        raise
    except (urllib.error.URLError, OSError) as e:
        raise _RemoteError(f"lectura remota falló: {e}", counter[0])
    counter[0] += len(body)
    if len(body) != end - start + 1:
        raise _RemoteError(
            f"rango corto: pedí {end - start + 1} bytes y llegaron "
            f"{len(body)}: {url}", counter[0])
    return body


def _even_order(n):
    """Orden determinista que reparte: primero los extremos y el
    centro, luego los cuartos… (van der Corput), para muestrear capas
    repartidas y no solo las primeras."""
    def key(i):
        x, f = i + 1, 0.5
        r = 0.0
        while x:
            if x & 1:
                r += f
            x >>= 1
            f /= 2
        return r
    return sorted(range(n), key=key)


def _sample_remote_tensors(tensors, sample_tensors):
    """Tensores 2D a medir en remoto: round-robin por componente
    (nombre sin layers.N) y capas repartidas dentro de cada uno."""
    groups = defaultdict(list)
    for name, meta in tensors.items():
        if len(meta["shape"]) == 2 and meta["dtype"] in _ST_DTYPES:
            comp = re.sub(r"layers\.\d+\.", "layers.N.", name)
            groups[comp].append(name)
    queues = []
    for comp in sorted(groups):
        names = sorted(groups[comp])
        queues.append([names[i] for i in _even_order(len(names))])
    picked = []
    while queues and len(picked) < sample_tensors:
        queues = [q for q in queues if q]
        for q in queues:
            if len(picked) >= sample_tensors:
                break
            picked.append(q.pop(0))
    return picked


def _model_summary_remote(url, max_bytes, sample_tensors):
    """model_summary de un .safetensors remoto por rangos HTTP:
    inventario completo desde la cabecera y métricas 2D de tensores
    muestreados dentro del presupuesto de bytes. No descarga el
    fichero entero; bytes_transferred dice lo que costó."""
    counter = [0]
    try:
        head = _http_range(url, 0, 7, counter)
        (hlen,) = struct.unpack("<Q", head)
        if hlen <= 0 or hlen > 64 * 1024 * 1024:
            raise _RemoteError(
                f"cabecera safetensors implausible ({hlen} bytes): "
                f"{url}", counter[0])
        if 8 + hlen > max_bytes:
            raise _RemoteError(
                f"la cabecera ({8 + hlen} bytes) supera el "
                f"presupuesto max_bytes={max_bytes}", counter[0])
        header = json.loads(_http_range(url, 8, 8 + hlen - 1, counter))
        tensors = {k: v for k, v in header.items()
                   if k != "__metadata__"}
        base = 8 + hlen
        metrics2d = {}
        sampled = []
        for name in _sample_remote_tensors(tensors, sample_tensors):
            meta = tensors[name]
            ini, fin = meta["data_offsets"]
            size = fin - ini
            if counter[0] + size > max_bytes:
                continue  # no cabe; quizá otro más pequeño sí
            raw = _http_range(url, base + ini, base + fin - 1, counter)
            entry = (None, meta["dtype"], list(meta["shape"]), 0, size)
            metrics2d[name] = _tensor_2d_metrics(entry, _np(), raw=raw)
            sampled.append(name)
    except _RemoteError as e:
        return {"ok": False, "error": str(e),
                "bytes_transferred": e.transferred,
                "hint": "URL directa a un .safetensors con soporte "
                        "Range (p. ej. resolve de HF); sin Range no "
                        "se descarga el fichero entero"}
    except (ValueError, KeyError, struct.error) as e:
        return {"ok": False,
                "error": f"cabecera safetensors ilegible: {e}",
                "bytes_transferred": counter[0]}
    total = 0
    components = {}
    for name, meta in tensors.items():
        n = 1
        for d in meta["shape"]:
            n *= d
        total += n
        comp = re.sub(r"layers\.\d+\.", "layers.N.", name)
        c = components.setdefault(comp, {"params": 0, "tensors": 0})
        c["params"] += n
        c["tensors"] += 1
    for c in components.values():
        c["params_share"] = round(c["params"] / total, 4) if total else 0.0
    view, patterns = _outlier_view(metrics2d)
    config = {}
    cap = min(262144, max_bytes - counter[0])
    if url.endswith(".safetensors") and cap > 0:
        try:  # config.json hermano, acotado; si no está, sin config
            req = urllib.request.Request(
                url.rsplit("/", 1)[0] + "/config.json",
                headers={"Accept-Encoding": "identity",
                         "User-Agent": "wsplang-mcp/model_summary"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = resp.read(cap + 1)
            counter[0] += len(body)
            if len(body) <= cap:
                raw_cfg = json.loads(body)
                config = {k: raw_cfg[k] for k in
                          ("architectures", "model_type", "hidden_size",
                           "num_hidden_layers", "num_attention_heads",
                           "num_key_value_heads", "intermediate_size",
                           "vocab_size", "tie_word_embeddings")
                          if k in raw_cfg}
        except (urllib.error.URLError, OSError, ValueError):
            config = {}
    return {"ok": True, "format": "safetensors-remote", "path": url,
            "tensors_total": len(tensors), "params_total": total,
            "dtypes": dict(Counter(m["dtype"]
                                   for m in tensors.values())),
            "config": config,
            "components": dict(sorted(components.items(),
                                      key=lambda kv: -kv[1]["params"])),
            "sampled_tensors": sampled,
            "bytes_transferred": counter[0],
            "max_bytes": max_bytes,
            **view, "patterns": patterns}


def _np():
    import numpy as np
    return np


@mcp.tool()
def model_summary(path: str, max_bytes: int = 64 * 1024 * 1024,
                  sample_tensors: int = 36) -> dict:
    """Revisa un modelo safetensors (fichero, directorio HF o índice con
    shards) o GGUF: tensores, parámetros, dtypes, config si hay, normas
    por capa y componente, y patrones medidos (tensores idénticos byte a
    byte, grupos con la misma norma, crecimiento de norma con la capa,
    mayores maxabs, spike por canal y curtosis en exceso de los
    tensores 2D, columnas muertas exactas). Solo lee, en el servidor:
    no consume presupuesto. Es la herramienta para revisar los modelos
    que wsp_* no puede leer.

    Si path es una URL http/https a un .safetensors (p. ej. el resolve
    de un repo HF público), lee por rangos HTTP sin descargar el
    fichero entero: inventario completo desde la cabecera y métricas
    2D de hasta sample_tensors tensores muestreados dentro de
    max_bytes, con bytes_transferred contado (lateral-xray
    2026-12-22: weight-xray reprodujo su veredicto remoto con
    32,12 MB frente a 988 MB; nuestro MCP no veía spike, curtosis ni
    columnas muertas, y solo leía en local)."""
    if path.startswith(("http://", "https://")):
        try:
            _np()
        except ImportError:
            return {"ok": False,
                    "error": "numpy no disponible en el python del servidor"}
        return _model_summary_remote(path, max_bytes, sample_tensors)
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
    metrics2d = {}
    for name, entry in tensors.items():
        if entry[1] not in _ST_DTYPES:
            continue
        stats[name] = {**_tensor_stats(entry, np),
                       "dtype": entry[1], "shape": entry[2]}
        if len(entry[2]) == 2:
            metrics2d[name] = _tensor_2d_metrics(entry, np)
    outlier_view, outlier_patterns = _outlier_view(metrics2d)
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
            **outlier_view,
            "patterns": patterns + outlier_patterns}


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

    Sin argumentos devuelve el índice de WSPLang.md (~206 KB) y un resumen
    de la spec 0.7. section='2' o un trozo del título busca en WSPLang.md;
    section='9.114' busca automáticamente la nota de ronda en
    docs/wsplang_0.7_spec.md (antes no la encontraba: solo indexaba
    WSPLang.md). doc='0.7' fuerza la spec 0.7 (sin section, índice de
    sus notas §9.N); doc='wsplang' (alias 'wsp-lang') fuerza WSPLang.md. full=True devuelve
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
                "hint": "doc='wsplang' o doc='0.7'"}
    if not doc_key:
        # Las notas de ronda viven en la spec 0.7, no en WSPLang.md.
        doc_key = "0.7" if re.fullmatch(r"9\.\d+", wanted) \
            else "wsp-lang"
    if doc_key == "0.7":
        spec = ROOT / "docs" / "wsplang_0.7_spec.md"
        version = "0.7"
        heading = r"^#{2,3} (.+)$"
    else:
        spec = ROOT / "WSPLang.md"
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
    ("riesgos", ("riesgo", "risk"),
     "riesgos declarados antes de medir"),
    ("suite", ("suite",),
     "suite completa"),
    ("ruff", ("ruff",),
     "ruff limpio"),
    ("nota_spec", ("9.", "spec 0.7"),
     "nota fechada en spec 0.7 (§9.N)"),
    ("nota_wsp", ("wsplang.md", "wsp-lang.md"),
     "entrada en WSPLang.md preservando el histórico"),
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
    ("nivel_5_90", ("nivel 5 ≥ 90", "nivel 5 >= 90"),
     "umbral nivel 5 ≥ 90 comidas en la puerta"),
    ("sin_bytes_nuevos", ("sin bytes nuevos",),
     "sin bytes nuevos, por separado de sin op nuevo"),
    ("bytes_4096", ("≤ 4096", "≤4096", "<= 4096", "<=4096"),
     "umbral bytes entrenados ≤ 4096 en la puerta"),
    ("herencia_valor200", ("valor200",),
     "herencia entera con valor200 heredero ≥ fresh"),
    ("herencia_comidas200", ("comidas200",),
     "guarda comidas200 heredero ≥ fresh en la herencia"),
    ("herencia_dolores200", ("dolores200",),
     "guarda dolores200 heredero ≤ fresh en la herencia"),
    ("epsilon_protocolo", ("epsilon 0,1", "epsilon 0.1"),
     "epsilon 0,1 entrenando y 0,02 heredero/fresh en el protocolo"),
    ("aptitud_invertido", ("aptitud sobre el gradiente",),
     "invertido cruza con aptitud sobre el gradiente"),
    ("epsilon_nacer", ("epsilon 0,02", "epsilon 0.02"),
     "epsilon 0,02 heredero y fresh en el protocolo"),
    ("entrenamiento_mixto", ("entrenamiento mixto",),
     "entrenamiento mixto 2/bayas/3/bayas/4/5 del protocolo"),
    ("inversion_500", ("inversion en 500", "inversión en 500"),
     "ley cambiante con inversion en 500 en la puerta"),
    ("cambios_333_666", ("333 y 666",),
     "ley que cambia dos veces en 333 y 666 en la puerta"),
    ("deriva_larga_rango", ("350-650", "350–650"),
     "rango 350-650 de la deriva larga en la puerta"),
    ("deriva_vieja_rango", ("400-600", "400–600"),
     "rango 400-600 de la deriva vieja en la puerta"),
    ("entrenamiento_secuencia", ("2/bayas/3/bayas/4/5",),
     "secuencia de entrenamiento mixto 2/bayas/3/bayas/4/5"),
    ("heredero_bytes", ("heredero de bytes",),
     "heredero de bytes en el protocolo de la puerta"),
    ("nada_encolado_cadena", ("nada encolado",),
     "nada encolado a la cadena; la cadena elige"),
    ("humo_20_semillas", ("20 semillas",),
     "humo previo de 20 semillas sin puerta medida"),
    ("humo_sin_puerta", ("sin puerta medida",),
     "humo previo sin puerta medida, por separado"),
    ("historico_preservado",
     ("preservando el historico", "preservando el histórico"),
     "nota y entrada preservando el historico"),
    ("sin_clase_inerte", ("sin clase inerte",),
     "pieza sin clase inerte, declarada por separado"),
    ("congelado_no_entra", ("congelado no entra",),
     "congelado no entra en la pieza, declarado"),
    ("nada_nuevo_viaja", ("nada nuevo viaja",),
     "nada nuevo viaja en los bytes, declarado"),
    ("puerta_sin_mover", ("sin mover",),
     "puerta declarada antes de medir, sin mover"),
    ("declarada_antes", ("declarada antes de medir",),
     "puerta declarada antes de medir, por separado"),
    ("atribuciones_completas", ("atribuciones completas",),
     "atribuciones completas de controles y brazos"),
    ("checkpoint_demo", ("checkpoint",),
     "demo y humo con checkpoint por bloques o variante"),
    ("parametro_apagado", ("false es la",),
     "parametro apagado es la ronda anterior tal cual"),
    ("bytes_identicos", ("bytes identicos", "bytes idénticos"),
     "parametro apagado con bytes identicos, declarado"),
    ("entrenando_base", ("entrenando igual que la base",),
     "entrenando igual que la base como la base, declarado"),
    ("signos", ("signos",),
     "signos contados en clase x lado, declarados"),
    ("fresh_bayas", ("fresh en bayas",),
     "fresh en bayas declarado en la herencia"),
    ("dosis_latidos", ("dosis contada en latidos",),
     "dosis contada en latidos, por separado de dosis"),
    ("head_empezar_cerrar", ("al empezar y al cerrar",),
     "HEAD remoto al empezar y al cerrar, por separado"),
    ("no_regresion", ("como no-regresion", "como no-regresión"),
     "puerta vieja entera como no-regresion, por separado"),
    ("demo_7080", ("7080 pruebas", "7.080 pruebas"),
     "demo de 7080 pruebas, por separado de demo"),
    ("variantes_evaluacion",
     ("variantes solo en evaluacion",
      "variantes solo en evaluación"),
     "humo con variantes solo en evaluacion, declarado"),
    ("candidato_entero", ("candidato entero",),
     "candidato entero en el humo, declarado por separado"),
    ("no_tocar_ajeno",
     ("no se toca", "no tocar", "fichero no tocado"),
     "fichero ajeno que no se toca, declarado"),
)


# Núcleo común de un plan lateral. Los equivalentes son los que los
# planes laterales reales ya usan (FWEM y weight-xray, 2026-12-22):
# «no toca la ronda 164», control «sin perturbar», «bytes contados»,
# «Negativa si…» declaraban el núcleo y las agujas literales de la
# ronda 166 no lo veían (3 ausencias sobre el plan xray completo).
# 2027-01-01 (barrio 2 lateral): repo documentation is now written
# in English, and a complete English lateral plan failed
# validate_plan on six checks whose needles were Spanish-only
# (bytes counted, risks, stop rule, nothing queued, chain
# untouched, secondary metric). English equivalents added;
# substance unchanged, Spanish plans validate as before.
_LATERAL_PLAN_CHECKS = (
    ("puerta", ("puerta", "gate"),
     "puerta declarada antes de medir"),
    ("controles", ("control",),
     "controles declarados (revuelta/apagada/sin memoria o equivalentes)"),
    ("control_revuelto", ("revuelt", "shuffled", "permutad",
                          "pieza_apagada", "apagad", "sin memoria",
                          "sin perturbar", "sin orden", "sin_clase",
                          "clase_revuelta"),
     "control revuelto/apagado/sin memoria o equivalente que no debe cruzar"),
    ("bytes", ("4096", "presupuesto de bytes", "igual bytes",
               "igual presupuesto", "bytes leidos", "bytes contados",
               "bytes transferidos", "menos bytes", "max-gb",
               "bytes counted", "byte budget", "bytes read",
               "equal bytes"),
     "presupuesto de bytes a igual coste (o bytes leídos/contados)"),
    ("riesgos", ("riesgo", "risk"),
     "riesgos declarados antes de medir"),
    ("parada", ("parada", "se descarta", "descartado si",
                "negativa si", "negativo si", "no cruza",
                "si no cruza", "no se pasa", "stop rule",
               "does not cross", "negative verdict"),
     "parada declarada si no cruza"),
    ("veredicto", ("veredicto", "negativ", "positiv", "parcial"),
     "veredicto honesto bajo la puerta"),
    ("mcp", ("mcp",),
     "uso y mejora del MCP (instrucción de Antonio)"),
    ("sin_push", ("sin commit ni push", "sin push", "no push",
                  "sin commit"),
     "sin commit ni push por el agente lateral"),
    ("nada_encolado", ("nada encolado", "no encolado", "sin encolar",
                       "nada se encola", "no se encola",
                       "nothing queued", "not queued"),
     "nada encolado a la cadena; la cadena elige"),
    ("sin_tocar_cadena", ("sin tocar la ronda", "sin tocar la cadena",
                          "no tocar la cadena", "no toca la ronda",
                          "no toca la cadena", "fuera de la cadena",
                          "sin tocar", "no tocar la ronda", "chain untouched",
                          "untouched"),
     "sin tocar la ronda en curso ni la cadena"),
    # Ronda 185: un plan lateral hueco de solo palabras
    # clave validaba; sustancia, no solo terminos.
    ("umbral_numerico",
     ("100 %", "100%", "bits/byte", "bits por byte", "exactitud",
      "≥", "≤", "< ", "> "),
     "umbral numérico de la puerta, no solo la palabra puerta"),
    ("brazos",
     ("brazo", "baseline", "store", "tabla", "compilado",
      "organismo", "control"),
     "brazos de comparación declarados"),
    ("retenido_ood",
     ("retenido", "fuera de distribución", "fuera de distribucion",
      "ood", "held"),
     "medida en retenido o fuera de distribución declarada"),
    # Ronda 186: las laterales JEPA revelaron que el modo
    # lateral no comprobaba control constante, checkpoint
    # ni umbral de metrica secundaria.
    ("constante",
     ("constante", "sin-cambio", "sin cambio", "baseline",
               "constant"),
     "control constante o sin-cambio declarado"),
    ("checkpoint",
     ("checkpoint", "reanudar", "reanudable"),
     "checkpoint o reanudacion de la medida declarada"),
    ("metrica_secundaria",
     ("metrica secundaria", "métrica secundaria",
      "correlacion", "correlación", "dolores ≤", "dolores <=",
      "secondary metric"),
     "umbral de metrica secundaria declarado"),
)

# Perfiles condicionales de plan lateral (propuestas acumuladas
# 2026-12-24/25/26: looped, diez-pasos fases 4-8 y formulas,
# leer-datos, transpilador-pesos, realizado). Casi todas las
# exigencias solo aplican a un tipo de lateral —licencia si se
# revisa trabajo externo, estado de Adam si hay fórmula que
# sustituye entrenamiento, masa residual si se truncan tablas—:
# exigirlas a toda lateral rompería planes internos honestos
# (medido: licencia aparece en 1 de los 14 planes del 25/26) y
# convertiría validate_plan en un rosario de palabras clave.
# Por eso son perfiles opt-in: profile="externo,formula" añade
# esas comprobaciones como obligatorias; sin perfil, el núcleo
# de arriba decide igual que antes y cuatro declaraciones
# universales salen como warnings sin invalidar.
_LATERAL_PROFILE_CHECKS = {
    "externo": (
        ("licencia_procedencia",
         ("licencia", "procedencia"),
         "licencia y procedencia del trabajo externo, antes de ejecutar"),
        ("ejecucion_o_lectura",
         ("solo se lee", "solo lectura", "se ejecuta", "no se ejecuta",
          "ejecutar codigo", "ejecutar código"),
         "si el codigo de terceros se ejecuta o solo se lee"),
        ("afirmacion_vs_medido",
         ("afirmacion del autor", "afirmación del autor", "autor afirma",
          "medido propio", "no reproducido", "sin reproducir",
          "reproducido por nosotros"),
         "distinguir afirmacion del autor, medido propio y no reproducido"),
        ("escala_ruido",
         ("escala del ruido", "escala de ruido", "ruido de mezcla",
          "perturbacion", "perturbación"),
         "escala del ruido en controles de mezcla/perturbacion"),
        ("coste_inferencia_bucle",
         ("punto fijo", "por bucle", "coste de inferencia",
          "bucles hasta"),
         "coste de inferencia por bucle y bucles hasta punto fijo"),
        ("mecanismo_dado_o_descubierto",
         ("dado o descubierto", "dada o descubierta", "viene dado",
          "estructura dada", "mecanismo dado"),
         "si el mecanismo viene dado por la fuente o se descubre"),
    ),
    "formula": (
        ("descripcion_viaja",
         ("descripcion que viaja", "descripción que viaja",
          "bits que viajan", "bytes que viajan", "que viaja",
          "materializad"),
         "que cuenta como descripcion que viaja frente a artefacto materializado"),
        ("coste_reloj",
         ("reloj", "tiempo cpu", "coste de computo", "coste computo",
          "coste de cómputo", "jacobiano"),
         "coste de reloj (y jacobianos recalculados) frente a ejecutar lo sustituido"),
        ("estado_optimizador",
         ("estado del optimizador", "momentos de adam", "precondicionador",
          "optimizador"),
         "estado del optimizador (momentos/precondicionador) y sus bits"),
        ("descripcion_incremental",
         ("desde cero o incremental", "incremental dado",
          "dado checkpoint", "descripcion incremental",
          "descripción incremental"),
         "si la descripcion es desde cero o incremental dado checkpoint"),
        ("simulacion_vs_forma_cerrada",
         ("forma cerrada", "simula el optimizador", "recurrencia exacta",
          "linealizado"),
         "si simula el optimizador sobre linealizado o es forma cerrada"),
        ("suelo_descripcion",
         ("checkpoint comprimido", "fp32 crudo", "suelo de descripcion",
          "suelo honesto"),
         "suelo de descripcion honesto (checkpoint comprimido, no FP32 crudo)"),
        ("que_se_linealiza",
         ("se linealiza", "linealiza logits", "linealizar logits",
          "logits frente a probabilidades"),
         "que se linealiza (logits frente a probabilidades)"),
        ("hiperparametros_libres",
         ("hiperparametro", "hiperparámetro", "lr ", "learning rate"),
         "hiperparametros que el plan deja libres (lr, arquitectura, semillas)"),
        ("exacta_o_aproximacion",
         ("exacta bajo", "aproximacion", "aproximación",
          "supuestos de la formula", "supuestos de la fórmula"),
         "si la formula es exacta bajo supuestos o aproximacion, y cuales"),
        ("historial_bytes",
         ("historial en bytes", "pesos pasados", "historial de pesos"),
         "historial en bytes cuando extrapola desde pesos pasados"),
    ),
    "entrenamiento": (
        ("estado_optimizador",
         ("estado del optimizador", "momentos de adam", "precondicionador",
          "optimizador"),
         "estado del optimizador y sus bits"),
        ("semilla_orden_estado",
         ("semilla", "orden de datos"),
         "semilla/orden de datos como parte del estado y de la descripcion"),
        ("control_semilla_alterada",
         ("semilla alterada", "otra semilla", "semilla cambiada"),
         "control de semilla alterada que demuestre que el orden importa"),
        ("retenido_tipo",
         ("iid", "ood compositivo", "compositivo", "composicional"),
         "si el retenido es iid u OOD compositivo"),
        ("suelo_referencia",
         ("suelo", "aprenda de verdad", "generaliza de verdad",
          "no trivial", "alias de la particion", "alias de la partición",
          "anti-generalizacion", "anti-generalización", "bajo el azar"),
         "suelo de referencia, alias de la particion y anti-generalizacion bajo el azar"),
        ("curva_intermedia",
         ("curva ood", "curva intermedia", "curva hasta",
          "por tramos", "horizonte"),
         "curva OOD intermedia o por tramos, no solo el final"),
        ("receta_literatura",
         ("literatura", "grokking", "regimen", "régimen"),
         "justificacion de la receta frente a la literatura"),
        ("etapa_bloqueada",
         ("etapa b", "bloqueada si", "no se pasa a", "veredicto propio"),
         "etapa siguiente bloqueada si la anterior no cruza, con veredicto propio"),
    ),
    "comparacion": (
        ("descripcion_viaja",
         ("descripcion que viaja", "descripción que viaja",
          "bits que viajan", "bytes que viajan", "que viaja",
          "materializad"),
         "que cuenta como descripcion que viaja frente a artefacto materializado"),
        ("bytes_por_brazo",
         ("bytes por brazo", "serializacion", "serialización",
          "bytes que viajan por brazo"),
         "como se cuentan los bytes que viajan por brazo (exacta o aproximada)"),
        ("coste_experiencias",
         ("experiencias", "coste en vida", "tiempo de reloj",
          "reloj cpu"),
         "tiempo de reloj CPU frente a coste en experiencias/vida"),
        ("presupuesto_brazo_comparacion",
         ("presupuesto de computo", "presupuesto de cómputo",
          "pasos del brazo", "brazo backprop", "backprop de comparacion",
          "backprop de comparación"),
         "presupuesto de computo/pasos del brazo de comparacion (backprop)"),
        ("masa_residual",
         ("masa residual", "residual honesto", "top-k", "truncar"),
         "masa de probabilidad residual al truncar tablas (top-k)"),
        ("emparejados",
         ("misma semilla", "mismos bytes", "misma vida", "emparejad"),
         "candidatos emparejados: misma semilla, bytes y vida entre brazos"),
        ("horizonte_tramos",
         ("por tramos", "horizonte", "tramos de vida"),
         "discriminacion de horizonte: resultados por tramos, no solo al final"),
        ("estructura_dada_o_descubierta",
         ("dada o descubierta", "dado o descubierto", "estructura dada",
          "features dadas", "representacion contiene",
          "representación contiene"),
         "si la estructura/features son dadas o descubiertas"),
    ),
    "edicion": (
        ("curva_colapso",
         ("curva hasta colapso", "hasta colapso", "curva de colapso",
          "en flujo"),
         "curva hasta colapso al editar pesos en flujo"),
        ("escala_ruido",
         ("escala del ruido", "escala de ruido", "perturbacion",
          "perturbación"),
         "escala del ruido en controles de perturbacion"),
        ("control_sin_estructura",
         ("sin estructura", "retire la estructura", "retira la estructura",
          "sin producto", "aditivo sin"),
         "control que retire la estructura compositiva, no solo revuelto"),
        ("estructura_dada_o_descubierta",
         ("dada o descubierta", "dado o descubierto", "estructura dada",
          "representacion contiene", "representación contiene",
          "escala elegida", "frecuencias elegidas"),
         "si la representacion contiene la ley buscada y escala/frecuencias elegidas"),
    ),
}

# Declaraciones que toda lateral deberia considerar pero que no
# invalidan: salen en "warnings" si faltan (propuestas diez-pasos,
# leer-datos, transpilador y fase 8, en su parte universal).
_LATERAL_WARNING_CHECKS = (
    ("descripcion_viaja",
     ("descripcion que viaja", "descripción que viaja", "bits que viajan",
      "bytes que viajan", "que viaja", "materializad",
      "description that travels", "materialized"),
     "que cuenta como descripcion que viaja frente a artefacto materializado"),
    ("coste_reloj_experiencias",
     ("reloj", "experiencias", "coste de computo", "coste computo",
      "clock", "episode cost"),
     "coste de reloj frente a coste en experiencias/vida"),
    ("estructura_dada_o_descubierta",
     ("dada o descubierta", "dado o descubierto", "estructura dada",
      "features dadas", "representacion contiene",
      "representación contiene", "mecanismo dado",
      "given or discovered", "given by the designer",
      "discovered from"),
     "si la estructura/mecanismo es dado o descubierto"),
    ("suelo_referencia_no_trivial",
     ("suelo", "aprenda de verdad", "generaliza de verdad", "no trivial",
      "floor", "non-trivial", "not trivial"),
     "suelo del brazo de referencia: que la puerta no sea trivial"),
)


@mcp.tool()
def validate_plan(text: str, kind: str = "round", profile: str = "",
                  base_note: str = "") -> dict:
    """Comprueba que un PLAN de ronda declara lo que la cadena exige antes
    de medir: puerta, controles, base que reproduce, veredicto honesto,
    uso del MCP, sin commit ni push, exclusión de nanowsp_key, humo
    previo, riesgos, suite completa, ruff limpio, nota fechada en
    spec 0.7, entrada en WSPLang.md, HEAD remoto verificado al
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
    umbrales nivel 4 ≥ 100 y
    nivel 5 ≥ 90 y sin bytes nuevos por separado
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
    comprobaba; y desde la ronda 167 el umbral
    nivel 5 ≥ 90 y «sin bytes nuevos» por separado
    de «sin op nuevo», que la puerta y la pieza
    declaran siempre y validate_plan solo
    comprobaba a medias; y desde la ronda 169 las
    guardas comidas200 y dolores200 de la herencia,
    que la puerta declara siempre junto al valor200
    y validate_plan no comprobaba; y desde la ronda
    170 el epsilon del protocolo (0,1 entrenando,
    0,02 heredero y fresh) y la aptitud del invertido
    sobre el gradiente solo, que el plan declara
    siempre y validate_plan no comprobaba; y desde
    la ronda 171 el epsilon 0,02 de heredero y fresh
    por separado del 0,1 entrenando, y el
    entrenamiento mixto, que el plan declara
    siempre y validate_plan no comprobaba; y desde
    la ronda 172 la inversion en 500 de la ley
    cambiante y los cambios 333 y 666 de la que
    cambia dos veces, que la puerta declara siempre
    y validate_plan no comprobaba; y desde la ronda
    173 los rangos 350-650 y 400-600 de las derivas
    larga y vieja por separado, que decir «deriva
    larga» o «deriva vieja» a secas no declaraba;
    y desde la ronda 174 la secuencia de
    entrenamiento 2/bayas/3/bayas/4/5 y el
    heredero de bytes por separado; y desde la
    ronda 175 nada encolado con la cadena
    eligiendo y el humo de 20 semillas por
    separado, que el plan declara siempre y
    validate_plan no comprobaba; y desde la ronda
    177 sin clase inerte, congelado no entra y
    nada nuevo viaja en los bytes por separado,
    que la pieza declara siempre y validate_plan
    no comprobaba; y desde la ronda 184 las
    variantes solo en evaluacion y el candidato
    entero del humo, que el plan declara siempre
    y validate_plan tampoco comprobaba).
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
    ronda de plan lateral (ronda 166). El núcleo lateral acepta los
    equivalentes que los planes reales usan («no toca la ronda N»,
    control sin perturbar, bytes contados/leídos, «Negativa si…»):
    las agujas literales dejaban fuera los planes FWEM y weight-xray
    completos (2026-12-22).
    Con kind="lateral", profile añade comprobaciones condicionales
    obligatorias según el tipo de lateral, separadas por comas:
    "externo" (revisar trabajo de terceros: licencia/procedencia,
    ejecutar o solo leer, afirmación del autor frente a medido,
    escala del ruido, coste por bucle hasta punto fijo, mecanismo
    dado o descubierto), "formula" (descripción que viaja, coste
    de reloj, estado del optimizador, incremental dado checkpoint,
    simulación frente a forma cerrada, suelo de descripción, qué
    se linealiza, hiperparámetros libres, exacta o aproximación,
    historial en bytes), "entrenamiento" (optimizador, semilla/
    orden como estado con control de semilla alterada, retenido
    iid u OOD compositivo, suelo de referencia, curva intermedia,
    receta frente a literatura, etapa bloqueada), "comparacion"
    (bytes por brazo, coste en experiencias, presupuesto del brazo
    backprop, masa residual al truncar, emparejados, horizonte por
    tramos, estructura dada o descubierta) y "edicion" (curva
    hasta colapso, escala del ruido, control sin estructura).
    Sin perfil el núcleo lateral decide como antes; cuatro
    declaraciones universales (descripción que viaja, coste de
    reloj/experiencias, estructura dada o descubierta, suelo de
    referencia no trivial) salen en "warnings" sin invalidar.
    base_note="9.N" avisa en warnings (base_note_stale) si la base
    declarada quedó atrás de la última nota de la spec, sin
    invalidar: en una lateral larga la cadena avanza debajo."""
    if kind not in ("round", "lateral"):
        return {"ok": False, "valid": False, "missing": [],
                "error": f"kind no válido: {kind!r} (round|lateral)"}
    profiles = [p.strip().lower() for p in profile.split(",") if p.strip()]
    unknown = [p for p in profiles if p not in _LATERAL_PROFILE_CHECKS]
    if unknown:
        return {"ok": False, "valid": False, "kind": kind, "missing": [],
                "error": f"profile no válido: {unknown} "
                         f"({'|'.join(_LATERAL_PROFILE_CHECKS)})"}
    if profiles and kind != "lateral":
        return {"ok": False, "valid": False, "kind": kind, "missing": [],
                "error": "profile solo aplica con kind='lateral'"}
    checks = list(_PLAN_CHECKS if kind == "round" else _LATERAL_PLAN_CHECKS)
    seen = {c[0] for c in checks}
    for p in profiles:
        for check in _LATERAL_PROFILE_CHECKS[p]:
            if check[0] not in seen:
                checks.append(check)
                seen.add(check[0])
    if not text.strip():
        return {"ok": False, "valid": False, "kind": kind,
                "profile": profiles,
                "missing": [c[0] for c in checks],
                "error": "texto vacío"}
    # Los planes se parten en lineas de ~60 columnas: una
    # frase declarada a caballo de dos lineas («ley que nace
    # / invertida», ronda 162) sigue estando declarada. Y los
    # acentos no deciden: «bytes leídos» y «bytes leidos»
    # declaran lo mismo.
    def fold(s):
        return "".join(c for c in unicodedata.normalize(
            "NFKD", " ".join(s.lower().split()))
            if not unicodedata.combining(c))
    low = fold(text)
    present = [name for name, needles, _ in checks
               if any(fold(n) in low for n in needles)]
    missing = [{"check": name, "needs": needs}
               for name, needles, needs in checks if name not in present]
    warnings = []
    if kind == "lateral":
        for name, needles, needs in _LATERAL_WARNING_CHECKS:
            if name not in seen and not any(
                    fold(n) in low for n in needles):
                warnings.append({"check": name, "needs": needs})
        if base_note.strip():
            declared = base_note.strip().lstrip("§").strip()
            current = _last_spec_note()
            if declared != current:
                warnings.append({
                    "check": "base_note_stale",
                    "needs": "base declarada al dia con la ultima nota spec",
                    "declared": declared, "current": current})
    return {"ok": not missing, "valid": not missing, "kind": kind,
            "profile": profiles,
            "present": present, "missing": missing,
            "warnings": warnings,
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
