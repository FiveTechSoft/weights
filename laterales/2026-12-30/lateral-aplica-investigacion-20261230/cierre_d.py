"""Cierre pieza D: ejecuta de verdad NanoWSP2 imprint_batch
via MCP del clon scratch, antes y despues del parche.
Uso: python cierre_d.py antes|despues1|despues2
Guarda results-cierre-d.json acumulando por clave."""
import itertools, json, os, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
clone = os.path.join(here, "clon-scratch")
outdir = os.path.join(here, "cierre-d-out")
os.makedirs(outdir, exist_ok=True)
VENV_PY = "/home/hatch/workspace/weights-improvement/venv/bin/python"

# pares deterministas: 8 digitos presentes -> el que falta
pairs = []
for i, perm in enumerate(itertools.permutations("123456789", 8)):
    if i % 4032 == 0:
        present = "".join(perm)
        missing = [d for d in "123456789" if d not in present][0]
        pairs.append({"prompt": present + "=", "target": missing})
    if len(pairs) >= 90:
        break
pairs_path = os.path.join(outdir, "pairs.json")
json.dump(pairs, open(pairs_path, "w"))

prog = f"""experiment cierre_d_falso_fallo:
    model: NanoWSP2
    objective: program_missing_digit_deduction_into_weights
    budgets:
        max_modified_weights = 200000
        target_parameter_fraction = 1.0
        max_delta_norm = 100.0
        allow_write = true
    steps:
        step init_architecture model=NanoWSP2 layers=4 d_model=128 heads=4 d_ff=256 vocab=256 seed=1337 out={outdir}/base.safetensors
        step imprint_batch file={pairs_path} layer=1 eta=5.0 out={outdir}/model.safetensors
"""
prog_path = os.path.join(outdir, "cierre-d.wspl")
open(prog_path, "w").write(prog)


class Mcp:
    def __init__(self):
        self.p = subprocess.Popen(
            [VENV_PY, os.path.join(clone, "engine/wsplang_mcp_server.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, cwd=clone)
        self.next_id = 1
        self.send({"jsonrpc": "2.0", "id": self.next_id,
                   "method": "initialize",
                   "params": {"protocolVersion": "2024-11-05",
                              "capabilities": {},
                              "clientInfo": {"name": "cierre-d",
                                             "version": "1"}}})
        self.initialize = self.read_id(self.next_id)
        self.next_id += 1
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def send(self, obj):
        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()

    def read_id(self, want):
        for _ in range(500):
            line = self.p.stdout.readline()
            if not line:
                return None
            obj = json.loads(line)
            if obj.get("id") == want:
                return obj
        return None

    def call(self, name, args):
        self.send({"jsonrpc": "2.0", "id": self.next_id,
                   "method": "tools/call",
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
        return self.p.stderr.read()[-800:]


def payload(resp):
    try:
        for item in resp["result"]["content"]:
            if item.get("type") == "text":
                try:
                    return json.loads(item["text"])
                except Exception:
                    return {"text": item["text"]}
    except Exception:
        pass
    return resp


if __name__ == "__main__":
    key = sys.argv[1]
    mcp = Mcp()
    out = {"initialize_ok": mcp.initialize is not None,
           "pairs": len(pairs),
           "model_exists_before": os.path.exists(
               os.path.join(outdir, "model.safetensors"))}
    out["check_program"] = payload(mcp.call(
        "check_program", {"program_path": prog_path}))
    out["run_program"] = payload(mcp.call(
        "run_program", {"program_path": prog_path}))
    out["stderr_tail"] = mcp.close()
    out["model_exists_after"] = os.path.exists(
        os.path.join(outdir, "model.safetensors"))
    path = os.path.join(here, "results-cierre-d.json")
    ev = {}
    if os.path.exists(path):
        ev = json.load(open(path, encoding="utf-8"))
    ev[key] = out
    json.dump(ev, open(path, "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False)[:5000])
