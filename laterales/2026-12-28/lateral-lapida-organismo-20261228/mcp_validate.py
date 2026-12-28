import json, subprocess, sys, os
here = os.path.dirname(os.path.abspath(__file__))
plan = open(os.path.join(here, "PLAN.md")).read()
p = subprocess.Popen([sys.executable, "/home/hatch/workspace/weights-improvement/weights/engine/wsplang_mcp_server.py"],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                     text=True, cwd="/home/hatch/workspace/weights-improvement/weights")
def send(obj):
    p.stdin.write(json.dumps(obj) + "\n"); p.stdin.flush()
send({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"lateral-lapida-organismo","version":"1"}}})
json.loads(p.stdout.readline())
send({"jsonrpc":"2.0","method":"notifications/initialized"})
send({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"validate_plan","arguments":{"text":plan,"kind":"lateral"}}})
send({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"round_status","arguments":{}}})
resps = {}
for _ in range(40):
    line = p.stdout.readline()
    if not line: break
    obj = json.loads(line)
    if obj.get("id") in (2, 3):
        resps[obj["id"]] = obj
    if len(resps) == 2: break
p.stdin.close()
try: p.wait(timeout=10)
except subprocess.TimeoutExpired: p.kill()
print(json.dumps(resps, indent=2, ensure_ascii=False)[:4000])
print("STDERR:", p.stderr.read()[-300:])
with open(os.path.join(here, "mcp_validate.json"), "w") as f:
    json.dump(resps, f, indent=2, ensure_ascii=False)
