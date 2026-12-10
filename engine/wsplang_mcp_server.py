"""Servidor MCP para WSP-Lang (stdio; opencode lo lanza)."""
import json
import subprocess
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("wsplang")
ENGINE = str(Path(__file__).resolve().parent / "wsplang.py")


def _run(*args):
    p = subprocess.run([sys.executable, ENGINE, *args], capture_output=True, text=True, timeout=1800,
                       cwd=Path(__file__).resolve().parent.parent, stdin=subprocess.DEVNULL)
    if p.returncode != 0:
        return {"error": p.stderr[-400:]}
    try:
        return json.loads(p.stdout)
    except Exception:
        return {"raw": p.stdout[-400:]}


@mcp.tool()
def compile_program(program_path: str) -> dict:
    """Compila y valida un programa WSP-Lang (.wspl).
    Devuelve el plan estructurado, pasos validados, y manifiesto de ejecución."""
    return _run(program_path)


@mcp.tool()
def list_programs() -> dict:
    """Lista los programas WSP-Lang disponibles en retos/wsplang/."""
    wsplang_dir = Path(__file__).resolve().parent.parent / "retos" / "wsplang"
    if not wsplang_dir.exists():
        return {"programs": []}
    programs = list(wsplang_dir.glob("*.wspl"))
    manifests = list(wsplang_dir.glob("*.manifest.json"))
    return {
        "programs": [p.name for p in programs],
        "manifests": [m.name for m in manifests],
        "total": len(programs)
    }


@mcp.tool()
def get_manifest(program_name: str) -> dict:
    """Obtiene el manifiesto de un programa WSP-Lang compilado."""
    manifest_path = Path(__file__).resolve().parent.parent / "retos" / "wsplang" / f"{program_name}.manifest.json"
    if not manifest_path.exists():
        return {"error": f"manifiesto no encontrado: {program_name}"}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@mcp.tool()
def validate_syntax(text: str) -> dict:
    """Valida sintaxis WSP-Lang sin compilar. Devuelve errores si los hay."""
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.wspl', delete=False, encoding='utf-8') as f:
        f.write(text)
        temp_path = f.name
    try:
        result = _run(temp_path)
        return result
    finally:
        Path(temp_path).unlink(missing_ok=True)


@mcp.tool()
def get_spec() -> dict:
    """Devuelve la especificación WSP-Lang 0.1 (tipos, primitivas, sintaxis)."""
    spec_path = Path(__file__).resolve().parent.parent / "WSP-LANG.md"
    if not spec_path.exists():
        return {"error": "especificación no encontrada"}
    return {"content": spec_path.read_text(encoding="utf-8"), "version": "0.1"}


if __name__ == "__main__":
    mcp.run(transport="stdio")