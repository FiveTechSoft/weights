"""Inventario cierre 1.0: AST + conteos, sin importar el repo clonado."""
import ast, glob, json, os, re
here = os.path.dirname(os.path.abspath(__file__))
repo = os.path.join(here, "clon")

def top_assigns(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            try:
                out[name] = ast.literal_eval(node.value)
            except Exception:
                if isinstance(node.value, ast.BinOp):
                    parts = []
                    def collect(n):
                        if isinstance(n, ast.BinOp):
                            collect(n.left); collect(n.right)
                        elif isinstance(n, ast.Name):
                            parts.append(("ref", n.id))
                        else:
                            try: parts.append(("lit", ast.literal_eval(n)))
                            except Exception: pass
                    collect(node.value)
                    out[name] = ("union", parts)
                elif isinstance(node.value, ast.Dict):
                    out[name] = {"__keys__": [k.value for k in node.value.keys
                                              if isinstance(k, ast.Constant)]}
    return out

w = top_assigns(os.path.join(repo, "engine/wsplang.py"))
o = top_assigns(os.path.join(repo, "engine/wsplang_ops.py"))

def resolve(name, src=w):
    v = src.get(name)
    if isinstance(v, tuple) and v and v[0] == "union":
        s = set()
        for kind, part in v[1]:
            s |= resolve(part, src) if kind == "ref" else set(part)
        return s
    return set(v) if isinstance(v, (set, list)) else set()

allowed, implemented = resolve("OPS_ALLOWED"), resolve("IMPLEMENTED_OPS")
stubs = resolve("STUB_OPS")
handlers = set(o.get("OP_HANDLERS", {}).get("__keys__", []))
skipped = set(o.get("SKIPPED_OPS", {}).keys()) if isinstance(o.get("SKIPPED_OPS"), dict) else set()
schemas = w.get("STEP_ARG_SCHEMAS", {})
schema_ops = set(schemas.keys()) if isinstance(schemas, dict) else set()

def grep1(path, pat):
    txt = open(os.path.join(repo, path), encoding="utf-8", errors="replace").read()
    m = re.search(pat, txt, re.M)
    return m.group(1) if m else None

# MCP tools por decorador
mcp_src = open(os.path.join(repo, "engine/wsplang_mcp_server.py"), encoding="utf-8").read()
tools = re.findall(r"@mcp\.tool\(\)\ndef (\w+)", mcp_src)
mcp_doc = open(os.path.join(repo, "docs/mcp_server.md"), encoding="utf-8").read()
setup_doc = open(os.path.join(repo, "WSP-MCP-SETUP.md"), encoding="utf-8").read()
tools_sin_doc = [t for t in tools if t not in mcp_doc and t not in setup_doc]

tests = sorted(os.path.basename(p) for p in glob.glob(os.path.join(repo, "tests/test_*.py")))
def area(pat): return [t for t in tests if re.search(pat, t)]
programs = glob.glob(os.path.join(repo, "programs/*.wspl"))
spec = open(os.path.join(repo, "docs/wsplang_specification.md"), encoding="utf-8").read()
spec_ops = sorted(set(re.findall(r"`step (\w+)`", spec)))
wf = open(os.path.join(repo, ".github/workflows/wsplang-tests.yml"), encoding="utf-8").read()

inv = {
 "remoto": "6214a2bbb9ef73f1379f002d9003a9c8cef63061",
 "runtime": {
   "version_engine": w.get("__version__"),
   "version_pyproject": grep1("pyproject.toml", r'^version = "([^"]+)"'),
   "lineas_wsplang_py": mcp_src.count("\n") and sum(1 for _ in open(os.path.join(repo,"engine/wsplang.py"))),
   "lineas_ops_py": sum(1 for _ in open(os.path.join(repo,"engine/wsplang_ops.py"))),
   "OPS_ALLOWED": len(allowed), "IMPLEMENTED_OPS": len(implemented),
   "OP_HANDLERS": len(handlers),
   "allowed_no_implemented": sorted(allowed - implemented),
   "implemented_no_handler": sorted(implemented - handlers),
   "handler_no_implemented": sorted(handlers - implemented),
   "STUB_OPS": sorted(stubs), "SKIPPED_OPS": sorted(skipped),
   "con_esquema": len(schema_ops & implemented),
   "sin_esquema_n": len(implemented - schema_ops),
   "sin_esquema": sorted(implemented - schema_ops),
   "max_delta_norm_menciones": len(re.findall(r"max_delta_norm",
       open(os.path.join(repo,"engine/wsplang.py"),encoding="utf-8").read())),
 },
 "spec": {
   "version_spec": grep1("docs/wsplang_specification.md", r"(1\.0\.0)"),
   "lineas_spec": spec.count("\n"),
   "ops_step_en_spec": len(spec_ops),
   "spec_ops_no_implemented": [s for s in spec_ops if s not in implemented],
   "implemented_no_en_spec_step": len(implemented - set(spec_ops)),
   "spec_07_secciones_9": len(re.findall(r"^##+ 9\.\d+", open(os.path.join(
       repo,"docs/wsplang_0.7_spec.md"),encoding="utf-8").read(), re.M)),
 },
 "mcp": {
   "tools": len(tools), "tools_lista": tools,
   "tools_sin_doc": tools_sin_doc,
   "lineas_server": mcp_src.count("\n"),
   "tests_mcp": area(r"mcp"),
   "compile_program_usa_cli_plan": "--plan" in mcp_src,
 },
 "tests": {
   "ficheros_test": len(tests),
   "wsplang": len(area(r"wsplang")), "mcp": len(area(r"mcp")),
   "spec": area(r"spec"), "e2e_nombre": area(r"e2e"),
   "round": len(area(r"round\d+")),
   "timeout_ci_min": re.search(r"timeout-minutes: (\d+)", wf).group(1),
 },
 "e2e": {
   "programas_wspl": len(programs),
   "matriz_check_existe": os.path.exists(os.path.join(repo,"docs/wsplang_programs_check_matrix.md")),
 },
}
print(json.dumps(inv, indent=2, ensure_ascii=False))
json.dump(inv, open(os.path.join(here, "inventario.json"), "w"), indent=2, ensure_ascii=False)
