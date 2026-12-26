import json, subprocess, sys
SERVER = "/home/hatch/workspace/weights-improvement/weights/engine/wsplang_mcp_server.py"
CWD = "/home/hatch/workspace/weights-improvement/weights"
MODEL = "/home/hatch/workspace/weights-improvement/models/Qwen2.5-0.5B/model.safetensors"
plan = open("/home/hatch/workspace/weights-improvement/lateral-codigos-capas-reales/PLAN.md").read()
calls = [
    ("validate_plan", {"text": plan, "kind": "lateral"}),
    ("model_summary", {"path": MODEL}),
    ("model_diff", {"a": MODEL, "b": MODEL}),
]
out = []
for name, args in calls:
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "lateral-codigos-capas", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
         "params": {"name": name, "arguments": args}},
    ]
    p = subprocess.run([sys.executable, SERVER],
                       input="\n".join(json.dumps(r) for r in reqs),
                       capture_output=True, text=True, timeout=300, cwd=CWD)
    lines = [l for l in p.stdout.splitlines() if l.strip()]
    print(f"=== {name} rc={p.returncode} lines={len(lines)}")
    for l in lines:
        print(l[:4000])
    print("STDERR tail:", p.stderr[-300:])
    out.append({"tool": name, "rc": p.returncode, "stdout": p.stdout})
json.dump(out, open("/home/hatch/workspace/weights-improvement/lateral-codigos-capas-reales/mcp_validate.json", "w"))
