"""Ejercita el MCP por stdio: round_status, server_info,
validate_plan lateral sobre PLAN.md. Solo lectura."""
import json, subprocess, sys
from pathlib import Path
ROOT = Path.home() / "workspace/weights-improvement/weights"
PY = str(Path.home() / "workspace/weights-improvement/venv/bin/python")

class Client:
    def __init__(self):
        self.p = subprocess.Popen([PY, "engine/wsplang_mcp_server.py"],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True)
        self.id = 0
    def send(self, method, params=None, notify=False):
        self.id += 1
        msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notify:
            msg["id"] = self.id
        self.p.stdin.write(json.dumps(msg) + "\n"); self.p.stdin.flush()
        if notify:
            return None
        return json.loads(self.p.stdout.readline())
    def call(self, name, args=None):
        r = self.send("tools/call", {"name": name, "arguments": args or {}})
        texts = [c.get("text", "") for c in r.get("result", {}).get("content", [])]
        joined = "\n".join(texts)
        try:
            payload = json.loads(joined)
        except Exception:
            payload = {"text_head": joined[:1000]}
        return {"tool": name, "payload": payload}
    def close(self):
        self.p.terminate()
        try:
            _, err = self.p.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            self.p.kill(); _, err = self.p.communicate()
        return err

def main():
    out = Path(sys.argv[1]); plan = Path(sys.argv[2])
    c = Client(); log = []
    log.append({"initialize": c.send("initialize", {
        "protocolVersion": "2024-11-05", "capabilities": {},
        "clientInfo": {"name": "lateral-cambio", "version": "1.0"}}).get("result")})
    c.send("notifications/initialized", notify=True)
    for name, args in [("round_status", {}), ("server_info", {}),
                       ("validate_plan", {"text": plan.read_text(encoding="utf-8"),
                                          "kind": "lateral"})]:
        r = c.call(name, args); log.append(r)
        p = r["payload"]
        print(name, "ok=", p.get("ok"), "valid=", p.get("valid"),
              "missing=", p.get("missing"), "last_note=", p.get("last_spec_note"))
    log.append({"stderr_tail": c.close()[-500:]})
    out.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", out)

if __name__ == "__main__":
    main()
