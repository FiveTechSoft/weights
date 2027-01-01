#!/usr/bin/env python3
"""MCP real por stdio: validate_plan lateral + server_info + round_status."""
import json, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
plan = open(os.path.join(here, "PLAN.md"), encoding="utf-8").read()
wspl = open(os.path.join(here, "predictive_coding.wspl"), encoding="utf-8").read()
VENV = "/home/hatch/workspace/weights-improvement/venv/bin/python"
py = VENV if os.path.exists(VENV) else sys.executable
p = subprocess.Popen([py, "/home/hatch/workspace/weights-improvement/weights/engine/wsplang_mcp_server.py"],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    text=True, cwd="/home/hatch/workspace/weights-improvement/weights")
def send(o): p.stdin.write(json.dumps(o)+"\n"); p.stdin.flush()
def read(w):
    for _ in range(50):
        line = p.stdout.readline()
        if not line: return None
        o = json.loads(line)
        if o.get("id") == w: return o
send({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"lateral-predictive-coding","version":"1"}}})
ev = {"initialize": read(1)}
send({"jsonrpc":"2.0","method":"notifications/initialized"})
for i,(name,args) in enumerate([("validate_plan",{"text":plan,"kind":"lateral"}),("server_info",{}),("round_status",{}),("validate_syntax",{"text":wspl})], start=2):
    send({"jsonrpc":"2.0","id":i,"method":"tools/call","params":{"name":name,"arguments":args}})
    ev[name] = read(i)
p.stdin.close()
try: p.wait(timeout=10)
except subprocess.TimeoutExpired: p.kill()
ev["stderr_tail"] = p.stderr.read()[-500:]
print(json.dumps(ev, indent=2, ensure_ascii=False))
json.dump(ev, open(os.path.join(here,"mcp_validate.json"),"w",encoding="utf-8"), indent=2, ensure_ascii=False)
