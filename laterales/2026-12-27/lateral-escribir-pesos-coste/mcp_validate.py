"""Valida PLAN.md con el MCP real por stdio, antes de medir."""
import json, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER = HERE.parent / "weights" / "engine" / "wsplang_mcp_server.py"
PY = HERE.parent / "venv" / "bin" / "python"
plan = (HERE / "PLAN.md").read_text()

proc = subprocess.Popen([str(PY), str(SERVER)], stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE, text=True)
def send(obj):
    proc.stdin.write(json.dumps(obj) + "\n"); proc.stdin.flush()
def recv():
    return json.loads(proc.stdout.readline())

send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2024-11-05", "capabilities": {},
    "clientInfo": {"name": "lateral-escribir-pesos-coste", "version": "1"}}})
print(json.dumps(recv())[:300])
send({"jsonrpc": "2.0", "method": "notifications/initialized"})
send({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
    "name": "validate_plan",
    "arguments": {"text": plan, "kind": "lateral"}}})
resp = recv()
print(json.dumps(resp, indent=2)[:4000])
(HERE / "mcp_validate.json").write_text(json.dumps(resp, indent=2))
proc.stdin.close(); proc.terminate()
