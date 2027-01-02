#!/usr/bin/env python3
"""Real MCP over stdio: validate_plan on PLAN.md, server_info,
round_status, validate_syntax on synthetic_learner_03.wspl. Server defaults to the
repo engine (../../engine/wsplang_mcp_server.py); override with
WSPLANG_MCP_SERVER (used in the lateral workspace against a scratch
copy of remote main d1026ef plus the English-needles fix)."""
import json, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
plan = open(os.path.join(here, "PLAN.md"), encoding="utf-8").read()
wspl = open(os.path.join(here, "synthetic_learner_03.wspl"), encoding="utf-8").read() \
    if os.path.exists(os.path.join(here, "synthetic_learner_03.wspl")) else ""
server = os.environ.get(
    "WSPLANG_MCP_SERVER",
    os.path.join(here, "..", "..", "engine", "wsplang_mcp_server.py"))
VENV = "/home/hatch/workspace/weights-improvement/venv/bin/python"
py = VENV if os.path.exists(VENV) else sys.executable
p = subprocess.Popen([py, server], stdin=subprocess.PIPE,
    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    cwd=os.path.dirname(os.path.dirname(server)))
def send(o): p.stdin.write(json.dumps(o)+"\n"); p.stdin.flush()
def read(w):
    for _ in range(80):
        line = p.stdout.readline()
        if not line: return None
        o = json.loads(line)
        if o.get("id") == w: return o
send({"jsonrpc":"2.0","id":1,"method":"initialize","params":{
  "protocolVersion":"2024-11-05","capabilities":{},
  "clientInfo":{"name":"lateral-synthetic-learner","version":"1"}}})
ev = {"server": server, "initialize": read(1)}
send({"jsonrpc":"2.0","method":"notifications/initialized"})
calls = [("validate_plan", {"text": plan, "kind": "lateral"}),
         ("server_info", {}), ("round_status", {})]
if wspl:
    calls.append(("validate_syntax", {"text": wspl}))
for i, (name, args) in enumerate(calls, start=2):
    send({"jsonrpc":"2.0","id":i,"method":"tools/call",
          "params":{"name":name,"arguments":args}})
    ev[name] = read(i)
p.stdin.close()
try: p.wait(timeout=15)
except subprocess.TimeoutExpired: p.kill()
ev["stderr_tail"] = p.stderr.read()[-500:]
out = os.environ.get("MCP_OUT", os.path.join(here, "mcp_validate.json"))
json.dump(ev, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
for k in ("validate_plan", "server_info", "round_status", "validate_syntax"):
    if k in ev:
        print(k, json.dumps(ev[k], ensure_ascii=False)[:1200])
