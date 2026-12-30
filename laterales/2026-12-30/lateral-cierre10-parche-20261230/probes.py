"""Sondas puerta cierre10: antes/despues sobre clon scratch."""
import json, os, subprocess, sys, tempfile
CLON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clon")
PY = "/home/hatch/workspace/weights-improvement/venv/bin/python"
PROGS = {
 "valid": "experiment valid:\nsteps:\n    step list_patches\n",
 "invalid": "experiment invalid:\nsteps:\n    step op_inventada_xyz\n",
 "stub": "experiment stub:\nsteps:\n    step leace_erase layers.1.mlp_out.weight vector=x.npz\n",
 "stub_ok": "experiment stub_ok:\nbudgets:\n    allow_stubs = true\nsteps:\n    step surprise_fwp prompt=hola\n",
}
out = {}
with tempfile.TemporaryDirectory() as d:
    for name, text in PROGS.items():
        p = os.path.join(d, name + ".wspl"); open(p, "w").write(text)
        for flag in ("--plan", "--check"):
            r = subprocess.run([PY, "engine/wsplang.py", p, flag], cwd=CLON,
                               capture_output=True, text=True, timeout=300)
            entry = {"exit": r.returncode}
            try:
                j = json.loads(r.stdout); entry["errors"] = j.get("errors")
                entry["validated"] = j.get("validated")
            except Exception:
                entry["stdout_tail"] = r.stdout[-200:]
            out[f"{name}{flag}"] = entry
    # MCP compile_program sobre invalido (servidor del clon por stdio)
    p = os.path.join(d, "invalid.wspl")
    proc = subprocess.Popen([PY, "engine/wsplang_mcp_server.py"], cwd=CLON,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    def send(o): proc.stdin.write(json.dumps(o) + "\n"); proc.stdin.flush()
    def read_id(w):
        for _ in range(80):
            line = proc.stdout.readline()
            if not line: return None
            o = json.loads(line)
            if o.get("id") == w: return o
    send({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"probes","version":"1"}}})
    read_id(1); send({"jsonrpc":"2.0","method":"notifications/initialized"})
    send({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"compile_program","arguments":{"program_path":p}}})
    resp = read_id(2); proc.stdin.close()
    try: proc.wait(timeout=10)
    except Exception: proc.kill()
    txt = ""
    try: txt = resp["result"]["content"][0]["text"]
    except Exception: pass
    try:
        j = json.loads(txt); out["mcp_compile_invalid"] = {"ok": j.get("ok"), "exit_code": j.get("exit_code")}
    except Exception:
        out["mcp_compile_invalid"] = {"raw": txt[:300]}
sys.path.insert(0, CLON)
from engine.wsplang import run_exit_code, IMPLEMENTED_OPS, STEP_ARG_SCHEMAS, validate_step_args, __version__
out["run_exit_code"] = {
 "stub_unauthorized": run_exit_code([{"status":"stub_result"}]),
 "stub_authorized": run_exit_code([{"status":"stub_result","stub_authorized":True}]),
 "skipped": run_exit_code([{"status":"skipped"}]),
 "skipped_confirm": run_exit_code([{"status":"skipped_confirm"}]),
 "ok": run_exit_code([{"status":"ok"}]),
}
missing = sorted(IMPLEMENTED_OPS - set(STEP_ARG_SCHEMAS))
out["schemas"] = {"implemented": len(IMPLEMENTED_OPS), "with_schema": len(IMPLEMENTED_OPS & set(STEP_ARG_SCHEMAS)),
                  "missing": missing,
                  "unknown_rejected_new": sum(1 for op in missing if validate_step_args(op, "bogus_xyz=1"))}
out["version_engine"] = __version__
import re
out["version_pyproject"] = re.search(r'version = "([^"]+)"', open(os.path.join(CLON,"pyproject.toml")).read()).group(1)
print(json.dumps(out, indent=2, ensure_ascii=False))
