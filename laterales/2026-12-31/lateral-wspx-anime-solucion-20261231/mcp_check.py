import json, os, subprocess, sys
here=os.path.dirname(os.path.abspath(__file__))
prog=open(os.path.join(here,"programa.wspl"),encoding="utf-8").read()
PYBIN="/home/hatch/workspace/weights-improvement/venv/bin/python"
p=subprocess.Popen([PYBIN,"/home/hatch/workspace/weights-improvement/weights/engine/wsplang_mcp_server.py"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,cwd="/home/hatch/workspace/weights-improvement/weights")
def send(o): p.stdin.write(json.dumps(o)+"\n"); p.stdin.flush()
def read_id(w):
    for _ in range(50):
        line=p.stdout.readline()
        if not line: return None
        o=json.loads(line)
        if o.get("id")==w: return o
send({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"lateral-wspx-solucion","version":"1"}}})
ev={"initialize":read_id(1)}
send({"jsonrpc":"2.0","method":"notifications/initialized"})
send({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"check_program","arguments":{"text":prog}}})
ev["check_program"]=read_id(2)
p.stdin.close(); p.wait(timeout=10)
open(os.path.join(here,"mcp_check.json"),"w").write(json.dumps(ev,indent=2,ensure_ascii=False))
print(json.dumps(ev["check_program"])[:800])
