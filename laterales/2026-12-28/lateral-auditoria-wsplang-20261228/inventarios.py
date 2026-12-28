"""Inventarios estaticos (AST, sin importar ni ejecutar el repo remoto)."""
import ast, json, os
here = os.path.dirname(os.path.abspath(__file__))
repo = os.path.join(here, "repo-remoto")

def sets_in(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            try:
                val = ast.literal_eval(node.value)
            except Exception:
                # union de conjuntos: READ_ONLY_OPS | {...}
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
                continue
            out[name] = val
    return out

w = sets_in(os.path.join(repo, "engine/wsplang.py"))
o = sets_in(os.path.join(repo, "engine/wsplang_ops.py"))

def resolve(name, seen=()):
    v = w.get(name)
    if isinstance(v, tuple) and v and v[0] == "union":
        s = set()
        for kind, part in v[1]:
            s |= resolve(part) if kind == "ref" else set(part)
        return s
    return set(v) if isinstance(v, (set, list)) else set()

allowed = resolve("OPS_ALLOWED"); implemented = resolve("IMPLEMENTED_OPS")
readonly = resolve("READ_ONLY_OPS"); core = resolve("CORE_OPS"); stubs = resolve("STUB_OPS")
handlers = set(o.get("OP_HANDLERS", {}).keys()) if isinstance(o.get("OP_HANDLERS"), dict) else set()
# OP_HANDLERS values are names, literal_eval fails -> parse keys via AST
tree = ast.parse(open(os.path.join(repo, "engine/wsplang_ops.py"), encoding="utf-8").read())
for node in tree.body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "OP_HANDLERS":
        handlers = {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
skipped = set(o.get("SKIPPED_OPS", {}).keys()) if isinstance(o.get("SKIPPED_OPS"), dict) else set()
schemas = w.get("STEP_ARG_SCHEMAS", {})
schema_ops = set(schemas.keys()) if isinstance(schemas, dict) else set()

inv = {
 "OPS_ALLOWED": len(allowed), "IMPLEMENTED_OPS": len(implemented),
 "READ_ONLY_OPS": len(readonly), "CORE_OPS": len(core), "STUB_OPS": sorted(stubs),
 "OP_HANDLERS": len(handlers), "SKIPPED_OPS": sorted(skipped),
 "allowed_no_implemented": sorted(allowed - implemented),
 "implemented_no_allowed": sorted(implemented - allowed),
 "implemented_no_handler": sorted(implemented - handlers),
 "handler_no_implemented": sorted(handlers - implemented),
 "handler_no_allowed": sorted(handlers - allowed),
 "skipped_en_implemented": sorted(skipped & implemented),
 "skipped_no_allowed": sorted(skipped - allowed),
 "con_esquema": len(schema_ops & implemented),
 "implemented_sin_esquema": sorted(implemented - schema_ops),
 "n_implemented_sin_esquema": len(implemented - schema_ops),
 "core_no_implemented": sorted(core - implemented),
 "stubs_en_handlers": sorted(stubs & handlers),
}
print(json.dumps(inv, indent=2, ensure_ascii=False))
json.dump(inv, open(os.path.join(here, "inventarios.json"), "w"), indent=2, ensure_ascii=False)
