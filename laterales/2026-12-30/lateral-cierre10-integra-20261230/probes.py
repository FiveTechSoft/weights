"""Sondas e2e integra cierre10+MCP+roadmap28 sobre clon scratch."""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
CLON = os.path.join(HERE, "clon")
PY = "/home/hatch/workspace/weights-improvement/venv/bin/python"
PROGS = {
 "valid": "experiment valid:\nsteps:\n    step list_patches\n",
 "invalid": "experiment invalid:\nsteps:\n    step op_inventada_integra\n",
 "stub": "experiment stub:\nsteps:\n    step leace_erase layers.1.mlp_out.weight vector=x.npz\n",
}
out = {}
with tempfile.TemporaryDirectory() as d:
    paths = {}
    for name, text in PROGS.items():
        p = os.path.join(d, name + ".wspl"); open(p, "w").write(text); paths[name] = p
        for flag in ("--plan", "--check"):
            r = subprocess.run([PY, "engine/wsplang.py", p, flag], cwd=CLON,
                               capture_output=True, text=True, timeout=300)
            entry = {"exit": r.returncode}
            try:
                j = json.loads(r.stdout); entry["errors_n"] = len(j.get("errors") or [])
                entry["validated"] = j.get("validated")
            except Exception:
                entry["stdout_tail"] = r.stdout[-200:]
            out[f"{name}{flag}"] = entry
    plan = open(os.path.join(HERE, "PLAN.md"), encoding="utf-8").read()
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
    def call(i, name, args):
        send({"jsonrpc":"2.0","id":i,"method":"tools/call",
              "params":{"name":name,"arguments":args}})
        resp = read_id(i)
        try: return json.loads(resp["result"]["content"][0]["text"])
        except Exception: return {"raw": str(resp)[:300]}
    send({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"probes-integra","version":"1"}}})
    read_id(1); send({"jsonrpc":"2.0","method":"notifications/initialized"})
    send({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}})
    tools = read_id(2)
    out["mcp_tools_n"] = len(tools["result"]["tools"])
    j = call(3, "compile_program", {"program_path": paths["invalid"]})
    out["mcp_compile_invalid"] = {"ok": j.get("ok"), "exit_code": j.get("exit_code")}
    j = call(4, "validate_plan", {"text": plan, "kind": "lateral"})
    out["mcp_validate_base"] = {"ok": j.get("ok"), "present": len(j.get("present") or []),
                                "missing": j.get("missing"), "warnings_n": len(j.get("warnings") or [])}
    j = call(5, "validate_plan", {"text": plan, "kind": "lateral", "profile": "inventado"})
    out["mcp_validate_bad_profile"] = {"ok": j.get("ok"), "error": str(j.get("error"))[:120]}
    j = call(6, "validate_plan", {"text": plan, "kind": "lateral", "profile": "externo,formula"})
    out["mcp_validate_profiles"] = {"ok": j.get("ok"), "missing": j.get("missing")}
    j = call(7, "wsp_stats", {"gguf": "data/loop_control_vector.gguf", "tensor": "blk.*"})
    out["mcp_wsp_stats_glob"] = {"ok": j.get("ok"), "error": str(j.get("error"))[:160]}
    proc.stdin.close()
    try: proc.wait(timeout=10)
    except Exception: proc.kill()
sys.path.insert(0, CLON)
from engine.wsplang import IMPLEMENTED_OPS, STEP_ARG_SCHEMAS, __version__
out["schemas"] = {"implemented": len(IMPLEMENTED_OPS),
                  "with_schema": len(IMPLEMENTED_OPS & set(STEP_ARG_SCHEMAS))}
out["version_engine"] = __version__
import re
out["version_pyproject"] = re.search(r'version = "([^"]+)"',
    open(os.path.join(CLON, "pyproject.toml")).read()).group(1)
road = open(os.path.join(CLON, "roadmap.md"), encoding="utf-8").read()
out["roadmap28"] = {"present": "## 28. De lo concreto" in road,
                    "after27": road.find("## 28.") > road.find("## 27."),
                    "update29": "Actualizacion 2026-12-27/28/29" in road}
print(json.dumps(out, indent=2, ensure_ascii=False))
