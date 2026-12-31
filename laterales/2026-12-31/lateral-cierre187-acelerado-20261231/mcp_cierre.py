"""MCP real del clon aplicado: validate_plan, server_info,
round_status y sonda compile_program invalido (falso exito)."""
import json, subprocess, os
here=os.path.dirname(os.path.abspath(__file__))
clon=os.path.join(here,"clon-main")
plan=open(os.path.join(here,"PLAN.md"),encoding="utf-8").read()
VENV="/home/hatch/workspace/weights-improvement/venv/bin/python"
p=subprocess.Popen([VENV,os.path.join(clon,"engine/wsplang_mcp_server.py")],
 stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,cwd=clon)
def send(o): p.stdin.write(json.dumps(o)+"\n"); p.stdin.flush()
def read_id(w):
 for _ in range(80):
  line=p.stdout.readline()
  if not line: return None
  o=json.loads(line)
  if o.get("id")==w: return o
send({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"cierre187","version":"1"}}})
ev={"initialize":read_id(1)}
send({"jsonrpc":"2.0","method":"notifications/initialized"})
calls=[("validate_plan",{"text":plan,"kind":"lateral"}),("server_info",{}),("round_status",{}),
 ("compile_program",{"program_path":os.path.join(here,"invalido.wspl")})]
for i,(name,args) in enumerate(calls,start=2):
 send({"jsonrpc":"2.0","id":i,"method":"tools/call","params":{"name":name,"arguments":args}})
 ev[name]=read_id(i)
p.stdin.close()
try: p.wait(timeout=10)
except subprocess.TimeoutExpired: p.kill()
ev["stderr_tail"]=p.stderr.read()[-500:]
open(os.path.join(here,"mcp_cierre.json"),"w",encoding="utf-8").write(json.dumps(ev,indent=2,ensure_ascii=False))
# resumen corto
def txt(o):
 try: return o["result"]["content"][0]["text"][:600]
 except Exception: return str(o)[:600]
for k in ["validate_plan","server_info","round_status","compile_program"]:
 print(k, txt(ev.get(k)))
