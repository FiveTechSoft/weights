"""Uso real del MCP de WSP-Lang por stdio antes de medir:
validate_plan kind='lateral' sobre PLAN.md, mas server_info y
round_status de solo lectura. Evidencia en mcp_validate.json.
No modifica el repo."""
import json, subprocess, sys, os

here = os.path.dirname(os.path.abspath(__file__))
plan = open(os.path.join(here, "PLAN.md"), encoding="utf-8").read()
VENV_PY = "/home/hatch/workspace/weights-improvement/venv/bin/python"
SERVER_PY = VENV_PY if os.path.exists(VENV_PY) else sys.executable
p = subprocess.Popen(
    [SERVER_PY,
     "/home/hatch/workspace/weights-improvement/weights/engine/wsplang_mcp_server.py"],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    text=True, cwd="/home/hatch/workspace/weights-improvement/weights")


def send(obj):
    p.stdin.write(json.dumps(obj) + "\n")
    p.stdin.flush()


def read_id(want):
    for _ in range(50):
        line = p.stdout.readline()
        if not line:
            return None
        obj = json.loads(line)
        if obj.get("id") == want:
            return obj
    return None


send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
      "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                 "clientInfo": {"name": "lateral-sudoku-web-dinamica",
                                "version": "1"}}})
evidence = {"initialize": read_id(1)}
send({"jsonrpc": "2.0", "method": "notifications/initialized"})
for i, (name, args) in enumerate([
        ("validate_plan", {"text": plan, "kind": "lateral"}),
        ("server_info", {}),
        ("round_status", {})], start=2):
    send({"jsonrpc": "2.0", "id": i, "method": "tools/call",
          "params": {"name": name, "arguments": args}})
    evidence[name] = read_id(i)
p.stdin.close()
try:
    p.wait(timeout=10)
except subprocess.TimeoutExpired:
    p.kill()
evidence["stderr_tail"] = p.stderr.read()[-500:]
# Resumen legible de validate_plan
try:
    txt = evidence["validate_plan"]["result"]["content"][0]["text"]
    vp = json.loads(txt)
    evidence["validate_plan_summary"] = {
        k: vp.get(k) for k in ("ok", "score", "max_score", "passed",
                               "missing", "warnings") if k in vp}
except Exception as e:
    evidence["validate_plan_summary"] = {"parse_error": str(e)}
print(json.dumps(evidence["validate_plan_summary"], indent=2,
                 ensure_ascii=False))
with open(os.path.join(here, "mcp_validate.json"), "w",
          encoding="utf-8") as f:
    json.dump(evidence, f, indent=2, ensure_ascii=False)
