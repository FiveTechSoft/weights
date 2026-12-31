"""Cliente MCP real por stdio contra engine/wsplang_mcp_server.py.

Uso: python mcp_client.py validate|run <brazo>
- validate: validate_plan kind='lateral' sobre PLAN.md (o
  PLAN-CORRECCION.md si existe y se pasa como argv[2]) antes de medir,
  mas server_info y round_status de solo lectura.
- run: check_program, compile_program y run_program sobre el .wspl
  del brazo indicado (sudoku.wspl / sudoku-revuelto.wspl /
  sudoku-base.wspl), uso real del MCP para compilar y ejecutar.
Guarda evidencia en mcp_evidence.json (acumula por clave).
Friccion conocida: el servidor necesita el venv del workspace
(python3 del sistema muere al importar mcp)."""
import json, subprocess, sys, os

here = os.path.dirname(os.path.abspath(__file__))
VENV_PY = "/home/hatch/workspace/weights-improvement/venv/bin/python"
SERVER_PY = VENV_PY if os.path.exists(VENV_PY) else sys.executable


class Mcp:
    def __init__(self):
        self.p = subprocess.Popen(
            [SERVER_PY,
             "/home/hatch/workspace/weights-improvement/weights/engine/wsplang_mcp_server.py"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True,
            cwd="/home/hatch/workspace/weights-improvement/weights")
        self.next_id = 1
        self.send({"jsonrpc": "2.0", "id": self.next_id, "method": "initialize",
                   "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                              "clientInfo": {"name": "lateral-sudoku-wsplang",
                                             "version": "1"}}})
        self.initialize = self.read_id(self.next_id)
        self.next_id += 1
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def send(self, obj):
        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()

    def read_id(self, want):
        for _ in range(200):
            line = self.p.stdout.readline()
            if not line:
                return None
            obj = json.loads(line)
            if obj.get("id") == want:
                return obj
        return None

    def call(self, name, args):
        self.send({"jsonrpc": "2.0", "id": self.next_id, "method": "tools/call",
                   "params": {"name": name, "arguments": args}})
        out = self.read_id(self.next_id)
        self.next_id += 1
        return out

    def close(self):
        self.p.stdin.close()
        try:
            self.p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.p.kill()
        return self.p.stderr.read()[-500:]


def tool_payload(resp):
    """Extrae el dict de la herramienta de la respuesta JSON-RPC."""
    try:
        content = resp["result"]["content"]
        for item in content:
            if item.get("type") == "text":
                try:
                    return json.loads(item["text"])
                except Exception:
                    return {"text": item["text"]}
    except Exception:
        pass
    return resp


def save_evidence(key, value):
    path = os.path.join(here, "mcp_evidence.json")
    ev = {}
    if os.path.exists(path):
        ev = json.load(open(path, encoding="utf-8"))
    ev[key] = value
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ev, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    mode = sys.argv[1]
    mcp = Mcp()
    out = {"initialize_ok": mcp.initialize is not None}
    if mode == "validate":
        plan_name = sys.argv[2] if len(sys.argv) > 2 else "PLAN.md"
        plan = open(os.path.join(here, plan_name), encoding="utf-8").read()
        out["validate_plan"] = tool_payload(
            mcp.call("validate_plan", {"text": plan, "kind": "lateral"}))
        out["server_info"] = tool_payload(mcp.call("server_info", {}))
        out["round_status"] = tool_payload(mcp.call("round_status", {}))
        out["stderr_tail"] = mcp.close()
        save_evidence("validate_" + plan_name, out)
    elif mode == "run":
        prog = os.path.join(here, sys.argv[2])
        out["check_program"] = tool_payload(
            mcp.call("check_program", {"program_path": prog}))
        out["compile_program"] = tool_payload(
            mcp.call("compile_program", {"program_path": prog}))
        out["run_program"] = tool_payload(
            mcp.call("run_program", {"program_path": prog}))
        out["stderr_tail"] = mcp.close()
        save_evidence("run_" + sys.argv[2], out)
    print(json.dumps(out, indent=2, ensure_ascii=False)[:6000])
