"""Uso real del MCP de WSP-Lang por stdio antes de medir el escalera inteligencia:
validate_plan kind='lateral' sobre PLAN-CORRECCION4.md, mas server_info y
round_status de solo lectura. Guarda la evidencia en mcp_validate_correccion4.json.
No modifica el repo."""
import json, subprocess, sys, os

here = os.path.dirname(os.path.abspath(__file__))
plan = open(os.path.join(here, "PLAN-CORRECCION4.md"), encoding="utf-8").read()
# Friccion MCP anotada: con el python3 del sistema el servidor muere al
# importar (ModuleNotFoundError: mcp) y el cliente solo ve BrokenPipe;
# hay que lanzar el servidor con el venv del workspace.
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
                 "clientInfo": {"name": "lateral-lenguaje-integrado-real", "version": "1"}}})
init = read_id(1)
send({"jsonrpc": "2.0", "method": "notifications/initialized"})
evidence = {"initialize": init}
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
print(json.dumps(evidence, indent=2, ensure_ascii=False))
with open(os.path.join(here, "mcp_validate_correccion4.json"), "w", encoding="utf-8") as f:
    json.dump(evidence, f, indent=2, ensure_ascii=False)
