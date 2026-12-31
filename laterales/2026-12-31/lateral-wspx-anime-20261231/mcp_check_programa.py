"""MCP real: check_program sobre el programa propuesto (op inexistente).
Guarda la evidencia del hueco en mcp_check_programa.json."""
import json, os, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
VENV_PY = "/home/hatch/workspace/weights-improvement/venv/bin/python"
p = subprocess.Popen(
    [VENV_PY,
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
                 "clientInfo": {"name": "lateral-wspx-anime-check", "version": "1"}}})
evidence = {"initialize": read_id(1)}
send({"jsonrpc": "2.0", "method": "notifications/initialized"})
send({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
      "params": {"name": "check_program",
                 "arguments": {"program_path": os.path.join(
                     here, "programa-propuesto.wspl")}}})
evidence["check_program"] = read_id(2)
p.stdin.close()
try:
    p.wait(timeout=10)
except subprocess.TimeoutExpired:
    p.kill()
print(json.dumps(evidence, indent=2, ensure_ascii=False))
with open(os.path.join(here, "mcp_check_programa.json"), "w",
          encoding="utf-8") as f:
    json.dump(evidence, f, indent=2, ensure_ascii=False)
