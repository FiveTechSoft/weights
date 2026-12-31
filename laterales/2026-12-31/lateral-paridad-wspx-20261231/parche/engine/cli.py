"""Entry points pip de WSP-Lang, con imports perezosos.

`wsplang --version`, `wsp --help` y `wsplang-mcp --help` responden
sin torch ni gguf instalados: las dependencias pesadas solo se
importan al ejecutar de verdad, y si faltan el error dice el
extra que hay que instalar en vez de soltar un traceback.
"""
from __future__ import annotations

import sys

from engine import __version__

USAGE = {
    "wsplang": ("wsplang <programa.wspl> | wsplang agent grep|info|diff ...\n"
                "  Ejecuta programas .wspl y ordenes de agente sobre pesos."),
    "wsp": ("wsp <orden> ...\n"
            "  Toolkit GGUF: info/tensors/stats/delta/diff/edit/eval."),
    "wsplang-mcp": ("wsplang-mcp\n"
                    "  Servidor MCP por stdio (27 herramientas)."),
    "wsp-vcs": ("wsp-vcs init|commit|log|branch|checkout|diff|merge|bisect\n"
                "  Versionado de pesos tipo Git."),
}


def _early(argv, prog):
    if argv and argv[0] in ("--version", "-V"):
        print(f"{prog} {__version__} (WSP-Lang)")
        return 0
    if argv and argv[0] in ("--help", "-h"):
        print(USAGE[prog])
        return 0
    return None


def _missing(prog, exc, extra):
    print(f"{prog}: falta una dependencia ({exc.name}). "
          f"Instala: pip install 'weights-wsp[{extra}]'", file=sys.stderr)
    return 2


def wsplang_main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    early = _early(argv, "wsplang")
    if early is not None:
        return early
    if argv and argv[0] == "agent":
        from engine.agent_tools import main as agent_main
        return agent_main(argv[1:])
    try:
        from engine.wsplang import main as wsplang_run
    except ImportError as exc:
        return _missing("wsplang", exc, "full")
    sys.argv = ["wsplang"] + argv
    return wsplang_run() or 0


def wsp_main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    early = _early(argv, "wsp")
    if early is not None:
        return early
    try:
        import wsp as wsp_module
    except ImportError as exc:
        return _missing("wsp", exc, "full")
    sys.argv = ["wsp"] + argv
    return wsp_module.main() or 0


def mcp_main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    early = _early(argv, "wsplang-mcp")
    if early is not None:
        return early
    try:
        from engine import wsplang_mcp_server as server
    except ImportError as exc:
        return _missing("wsplang-mcp", exc, "mcp")
    server.mcp.run(transport="stdio")
    return 0


def vcs_main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    early = _early(argv, "wsp-vcs")
    if early is not None:
        return early
    from engine.weight_vcs import main as vcs_run
    return vcs_run(argv)
