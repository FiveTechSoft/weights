"""Servidor MCP para el WSP Challenge, Causal Verification & NanoWSP Engine (stdio; opencode o cualquier cliente MCP lo lanza)."""
import json
import platform
import subprocess
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("wsp-challenge")
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from engine.safety import is_protected_tensor  # noqa: E402
ENGINE = _ROOT / "engine" / "challenge.py"
WSP_TOOL = _ROOT / "wsp.py"
_CREATION_FLAGS = {"creationflags": 0x08000000} if platform.system() == "Windows" else {}


def _wsp(fn, *args, **kw):
    """Llama a una función de wsp.py en proceso (peek|poke|semantic)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("wsp", WSP_TOOL)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:
        return {"error": str(e)[:600]}
    try:
        func = getattr(mod, fn)
        res = func(*args, **kw)
        if isinstance(res, dict):
            return res
        return {"salida": str(res)}
    except Exception as e:
        return {"error": str(e)[:600]}
    finally:
        if hasattr(mod, "close_readers"):
            mod.close_readers()


def _run(*args):
    p = subprocess.run([sys.executable, str(ENGINE), *args], capture_output=True, text=True, timeout=1800,
                       cwd=str(_ROOT), stdin=subprocess.DEVNULL, **_CREATION_FLAGS)
    if p.returncode != 0:
        return {"error": p.stderr[-400:]}
    try:
        return json.loads(p.stdout)
    except Exception:
        return {"raw": p.stdout[-400:]}


@mcp.tool()
def run_challenge(action: str, reto_id: str = "", answer_file: str = "") -> dict:
    """Retos progresivos del currículo WSP-40.
    action: 'next' (siguiente reto), 'brief' (reto concreto), 'submit' (responder: respuesta JSON en answer_file), 'expediente'.
    El evaluador NUNCA revela golds antes del submit; holdouts se sellan aparte."""
    if action == "next":
        return _run("reto")
    if action == "brief":
        return _run("reto", reto_id)
    if action == "submit":
        return _run("submit", reto_id, answer_file)
    if action == "expediente":
        return _run("expediente", reto_id)
    return {"error": "action: next|brief|submit|expediente"}


@mcp.tool()
def inspect_feedback(alias: str) -> dict:
    """Agregados de un run (aciertos/loops/caps) SIN golds de holdout."""
    return _run("feedback", alias)


@mcp.tool()
def experiment_history(n: int = 40) -> dict:
    """Historial de eventos + veredictos + challenge aprobados: memoria acumulativa."""
    return _run("historial", str(n))


@mcp.tool()
def sell_holdout(alias: str, dataset: str, port: int = 8950) -> dict:
    """Sellado de holdout (1 ejecución por candidato+set; después LOCKED). dataset: math500|diag|code|if."""
    return _run("sellar", alias, dataset, "-p", str(port))


@mcp.tool()
def record_verdict(candidato: str, verdict: str, notas: str = "") -> dict:
    """keep|discard de un candidato con notas. Mantener keep-if-better."""
    return _run("verdicto", candidato, verdict, notas)


@mcp.tool()
def engine_status() -> dict:
    """Estado del nivel y estado general del currículo WSP."""
    return _run("estado")


@mcp.tool()
def peek_weight(gguf: str, tensor: str, row: str = "", col: str = "", top: int = 10) -> dict:
    """`peek()`: leer un peso o anatomía de un tensor SIN modificarlo.
    gguf: ruta del modelo. tensor: nombre del tensor.
    row/col: índice opcional de fila/columna. top: k elementos destacados."""
    return _wsp("peek", gguf, tensor,
                row=int(row) if str(row).isdigit() else None,
                col=int(col) if str(col).isdigit() else None,
                k=int(top))


@mcp.tool()
def poke_weight(gguf: str, tensor: str, row: int, col: int, value: float, out: str = "") -> dict:
    """`poke()`: perturbar UN peso individual (requantiza solo su bloque; protegido por FORBIDDEN_TENSORS).
    value: valor de destino. out: ruta de salida opcional."""
    if is_protected_tensor(tensor):
        return {
            "status": "security_rejection",
            "error": f"SECURITY POLICY REJECTION: Tensor '{tensor}' is protected and forbidden from direct edit."
        }
    return _wsp("poke", gguf, tensor, str(row), str(col), str(value),
                out=out if out else None)


@mcp.tool()
def get_semantic_areas(gguf: str, tensor: str = "", row: str = "", col: str = "") -> dict:
    """Obtiene áreas semánticas y rol funcional anatómico en WSP-Lang.
    gguf: ruta al modelo GGUF.
    tensor: nombre del tensor (opcional). Si no se proporciona, devuelve centroides generales."""
    if not tensor:
        return _wsp("get_semantic_centroids", gguf)
    return _wsp("peek", gguf, tensor,
                row=int(row) if str(row).isdigit() else None,
                col=int(col) if str(col).isdigit() else None)


def _mcp_feasibility(mod, prog, steps, gguf: str = ""):
    from engine.wsplang_ops import SKIPPED_OPS
    feas_errors, feas_warnings = mod.check_feasibility(prog, steps, model_arg=gguf if gguf else None)
    filtered_errors = []
    for err in feas_errors:
        # Preserve backward compatibility for declarative plan-level protocol steps (observe, hypothesize, etc.)
        # while still rejecting unimplemented weight-editing ops (like poke), missing artifacts, and GGUF write mismatches.
        matched_protocol = next(
            (op for op, reason in SKIPPED_OPS.items() if "protocol" in reason and f"op '{op}' NO implementada" in err),
            None,
        )
        if matched_protocol is not None:
            feas_warnings.append(f"plan-level protocol step '{matched_protocol}' skipped in-engine")
        else:
            filtered_errors.append(err)
    return filtered_errors, feas_warnings


@mcp.tool()
def run_wsplang(program_path: str, execute: bool = True, gguf: str = "") -> dict:
    """Ejecuta un programa declarativo WSP-Lang (.wspl) con Strict Validation Gate y sandbox de seguridad.
    program_path: ruta al archivo .wspl.
    execute: si es True, ejecuta interactivamente los pasos."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("wsplang", str(_ROOT / "engine" / "wsplang.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    prog_file = Path(program_path)
    if not prog_file.exists():
        return {"error": f"Archivo {program_path} no encontrado"}
    text = prog_file.read_text(encoding="utf-8")
    prog = mod.parse_args_lines(text)
    steps, errors = mod.validate(prog)
    feas_errors, feas_warnings = _mcp_feasibility(mod, prog, steps, gguf)
    errors = errors + feas_errors
    plan = mod.plan_run(prog, steps)
    out = {"steps": steps, "plan": plan, "errors": errors, "warnings": feas_warnings, "valid": len(errors) == 0}
    if execute:
        if errors:
            out["ejecucion"] = [{
                "op": "validation",
                "status": "aborted",
                "error": f"Execution halted: {len(errors)} validation errors detected",
                "errors": errors
            }]
            return out
        out["ejecucion"] = mod.execute_plan_v4(plan, prog, model_path=gguf if gguf else None, dry_run=True)
    return out


@mcp.tool()
def execute_wsplang_code(code: str, gguf: str = "") -> dict:
    """Ejecuta un bloque de código WSP-Lang en memoria (inline) con validación estricta y sandbox.
    Soporta instrucciones v0.6/v0.7: ROSETTA_ALIGN, CROSS_PROJECT, MEMIT_IMPRINT, LEACE_ERASE, etc."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("wsplang", str(_ROOT / "engine" / "wsplang.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    prog = mod.parse_args_lines(code)
    steps, errors = mod.validate(prog)
    feas_errors, feas_warnings = _mcp_feasibility(mod, prog, steps, gguf)
    errors = errors + feas_errors
    plan = mod.plan_run(prog, steps)
    out = {"steps": steps, "plan": plan, "errors": errors, "warnings": feas_warnings, "valid": len(errors) == 0}
    if errors:
        out["ejecucion"] = [{
            "op": "validation",
            "status": "aborted",
            "error": f"Execution halted: {len(errors)} validation errors detected",
            "errors": errors
        }]
        return out
    out["ejecucion"] = mod.execute_plan_v4(plan, prog, model_path=gguf if gguf else None, dry_run=True)
    return out


@mcp.tool()
def run_nanowsp_benchmark(version: str = "nanowsp3") -> dict:
    """Ejecuta el benchmark o lee el reporte verificado de la serie NanoWSP (nanowsp1, nanowsp2, nanowsp3).
    version: 'nanowsp1' (80k), 'nanowsp2' (600k), 'nanowsp3' (3.28M con 5 temáticas)."""
    if version in ("nanowsp3", "3"):
        rep_p = _ROOT / "rig_runs" / "nanowsp3_thematic_benchmark_report.json"
        if rep_p.exists():
            try:
                return json.loads(rep_p.read_text(encoding="utf-8"))
            except Exception:
                pass
        p = subprocess.run([sys.executable, str(_ROOT / "scripts" / "demo_nanowsp3_capabilities.py")],
                           capture_output=True, text=True, timeout=120, cwd=str(_ROOT), **_CREATION_FLAGS)
        if rep_p.exists():
            return json.loads(rep_p.read_text(encoding="utf-8"))
        return {"stdout": p.stdout[-400:], "stderr": p.stderr[-400:], "returncode": p.returncode}
    elif version in ("nanowsp2", "2"):
        p = subprocess.run([sys.executable, str(_ROOT / "scripts" / "demo_nanowsp2_capabilities.py")],
                           capture_output=True, text=True, timeout=120, cwd=str(_ROOT), **_CREATION_FLAGS)
        return {"stdout": p.stdout[-500:], "returncode": p.returncode}
    elif version in ("nanowsp1", "1"):
        p = subprocess.run([sys.executable, str(_ROOT / "scripts" / "demo_nanowsp_capabilities.py")],
                           capture_output=True, text=True, timeout=60, cwd=str(_ROOT), **_CREATION_FLAGS)
        return {"stdout": p.stdout[-500:], "returncode": p.returncode}
    return {"error": "version must be 'nanowsp1', 'nanowsp2', or 'nanowsp3'"}


@mcp.tool()
def query_nanowsp3(prompt: str) -> dict:
    """Ejecuta una inferencia ultrarrápida (<2ms) sobre NanoWSP-3 en las 5 temáticas (SCI:, GEO:, CS:, LIT:, ACT:).
    prompt: prefijo formal (ej: 'SCI: Z79=', 'GEO: ESP=', 'CS: LNX=', 'LIT: HAM=', 'ACT: 3+4=')."""
    try:
        from engine.nanowsp3_runtime import NanoWSP3
        model = NanoWSP3()
        weights_p = _ROOT / "data" / "nanowsp3_weights.safetensors"
        if weights_p.exists():
            model.load_checkpoint(weights_p)
        hit, pred, prob = model.evaluate_recall(prompt, expected_target="")
        full_gen = model.generate(prompt, max_new_tokens=10)
        return {
            "prompt": prompt,
            "next_token_pred": pred,
            "confidence_pct": round(prob * 100, 2),
            "generated_text": full_gen,
            "model": "NanoWSP-3 (6-Layer, 3.28M)"
        }
    except Exception as e:
        return {"error": str(e)}


@mcp.tool()
def run_cross_model_procrustes(source_model: str = "MiMo-9B", target_model: str = "TinyLlama-1.1B", num_anchors: int = 2000) -> dict:
    """Obtiene o ejecuta el reporte de alineación Procrustes entre arquitecturas diferentes (WSP-Lang 0.6).
    source_model: modelo origen (MiMo-9B, 4096d). target_model: modelo destino (TinyLlama-1.1B, 2048d)."""
    report_p = _ROOT / "rig_runs" / "cross_model_transfer_report.json"
    if report_p.exists():
        try:
            return json.loads(report_p.read_text(encoding="utf-8"))
        except Exception:
            pass
    p = subprocess.run([sys.executable, str(_ROOT / "rig" / "cross_model_transfer.py")],
                       capture_output=True, text=True, timeout=180, cwd=str(_ROOT), **_CREATION_FLAGS)
    if report_p.exists():
        return json.loads(report_p.read_text(encoding="utf-8"))
    return {"stdout": p.stdout[-400:], "stderr": p.stderr[-400:], "returncode": p.returncode}


@mcp.tool()
def run_causal_contract(manifest_path: str = "") -> dict:
    """Inspecciona o ejecuta el protocolo de verificación causal WSP-Lang 0.7 (evaluación pareada de 4 vías: Base, Candidato, Placebo, Control Aleatorio)."""
    p = Path(manifest_path) if manifest_path else _ROOT / "rig_runs" / "cross_model_loop_transfer_v1_manifest.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"status": "manifest_not_found", "path": str(p), "help": "Run rig/exp_cross_model_loop_transfer_v1.py to generate."}


@mcp.tool()
def run_agent_loop_probe(endpoint: str = "http://127.0.0.1:8081/v1/chat/completions",
                         alias: str = "mcp-probe", n: int = 5, offset: int = 0,
                         repetition_penalty: float = 1.0, temperature: float = 0.3) -> dict:
    """Ejecuta el probe de bucles agénticos en llamadas a herramientas sobre prompts reales de terminal."""
    probe_script = _ROOT / "rig" / "agent_loop_probe.py"
    cmd = [
        sys.executable, str(probe_script),
        "--endpoint", endpoint,
        "--alias", alias,
        "--n", str(n),
        "--offset", str(offset),
        "--temperature", str(temperature),
        "--repetition-penalty", str(repetition_penalty)
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1200, cwd=str(_ROOT), **_CREATION_FLAGS)
    out_file = _ROOT / "rig_runs" / f"{alias}.json"
    if out_file.exists():
        try:
            return json.loads(out_file.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"stdout": p.stdout[-600:], "stderr": p.stderr[-400:], "returncode": p.returncode}


@mcp.tool()
def run_logic_probe(endpoint: str = "http://127.0.0.1:8081/v1/chat/completions",
                    n: int = 5, seed: int = 271828) -> dict:
    """Ejecuta el probe determinista de lógica de Horn (forward chaining sintético) sin dependencias."""
    probe_script = _ROOT / "rig" / "logic_probe.py"
    cmd = [
        sys.executable, str(probe_script),
        "--endpoint", endpoint,
        "--n", str(n),
        "--seed", str(seed)
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=str(_ROOT), **_CREATION_FLAGS)
    out_file = _ROOT / "rig_runs" / "logic-mimo-orig.json"
    if out_file.exists():
        try:
            return json.loads(out_file.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"stdout": p.stdout[-600:], "stderr": p.stderr[-400:], "returncode": p.returncode}


@mcp.tool()
def run_layer_envelope(layers: str = "10..22", peak: int = 16, bandwidth: float = 2.5,
                       envelope: str = "gaussian", vector: str = "data/u_critic_L16.npz",
                       out_gguf: str = "data/u_critic_control_vector.gguf") -> dict:
    """Calcula y exporta una envolvente multicapa coordinada (Gaussian/Cosine/Trapezoidal) para steering de LLMs."""
    from engine.wsplang import execute_plan_v4
    vec_path = _ROOT / vector if not Path(vector).is_absolute() else Path(vector)
    out_path = _ROOT / out_gguf if not Path(out_gguf).is_absolute() else Path(out_gguf)
    plan = {
        "pasos": [
            {
                "op": "layer_envelope",
                "args": f"{layers} peak={peak} bandwidth={bandwidth} envelope={envelope} vector={vec_path} out_gguf={out_path} n_layers=32"
            }
        ]
    }
    prog = {"__root__": [("model", "MiMo-9B")]}
    res = execute_plan_v4(plan, prog)
    if res and len(res) > 0:
        return res[0].get("result", {})
    return {"status": "error"}


@mcp.tool()
def run_wsplang_program(
    program: str,
    mode: str = "check",
    model: str = "",
    out_dir: str = "",
    forbid_stubs: bool = True,
) -> dict:
    """Valida, planifica, simula (dry-run) o ejecuta un programa WSP-Lang (.wspl o texto inline) con compute_summary y bloqueo de STUBs por defecto.
    program: ruta a archivo .wspl o código WSP-Lang inline.
    mode: check | plan | dry-run | run."""
    from engine.wsplang import run_program_text

    src_text = program
    if "\n" not in program:
        cand = Path(program)
        if not cand.is_absolute():
            cand = _ROOT / program
        if cand.is_file():
            src_text = cand.read_text(encoding="utf-8")
    try:
        return run_program_text(
            src_text,
            mode=mode,
            model=model or None,
            out_dir=out_dir or None,
            forbid_stubs=bool(forbid_stubs),
        )
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


if __name__ == "__main__":
    mcp.run(transport="stdio")
