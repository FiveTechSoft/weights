import json, subprocess, sys, os, time
SERVER = "/home/hatch/workspace/weights-improvement/weights/engine/wsplang_mcp_server.py"
CWD = "/home/hatch/workspace/weights-improvement/weights"
MODEL = "/home/hatch/workspace/weights-improvement/models/Qwen2.5-0.5B/model.safetensors"
HERE = os.path.dirname(os.path.abspath(__file__))
plan_name = sys.argv[1] if len(sys.argv) > 1 else "PLAN.md"
out_name = sys.argv[2] if len(sys.argv) > 2 else "mcp_validate.json"
plan = open(os.path.join(HERE, plan_name)).read()
calls = [
    ("validate_plan", {"text": plan, "kind": "lateral"}),
    ("model_summary", {"path": MODEL}),
]
out = []
for name, args in calls:
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "lateral-qwen4-extrae", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
         "params": {"name": name, "arguments": args}},
    ]
    proc = subprocess.Popen([sys.executable, SERVER], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, cwd=CWD)
    for r in reqs:
        proc.stdin.write(json.dumps(r) + "\n"); proc.stdin.flush()
    time.sleep(3); proc.stdin.close()
    stdout = proc.stdout.read(); stderr = proc.stderr.read()
    proc.wait(timeout=300)
    lines = [l for l in stdout.splitlines() if l.strip()]
    print(f"=== {name} rc={proc.returncode} lines={len(lines)}")
    for l in lines:
        print(l[:6000])
    print("STDERR tail:", stderr[-300:])
    out.append({"tool": name, "rc": proc.returncode, "stdout": stdout})
json.dump(out, open(os.path.join(HERE, out_name), "w"))
