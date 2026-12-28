"""Friccion MCP revelada al validar PLAN.md (sin tocar el repo):
validate_plan exige el fraseo exacto 'Presupuesto de bytes a igual
coste' y 'umbral metrica_secundaria: ...'; el mismo contenido con
fraseo equivalente ('presupuesto a igual coste <= 1536 B',
'umbral metrica_secundaria no aplica...') sale missing bytes y
metrica_secundaria (15/17). Mejora pequena y segura propuesta para
cuando la cadena lo elija: aceptar sinonimos en esos dos checks
(p.ej. 'bytes' + 'igual coste' en la misma frase, y
'metrica_secundaria' junto a un umbral numerico o a 'no aplica'
declarado). Este test reproduce la friccion contra el servidor
real por stdio; no modifica nada."""
import json, subprocess, sys, os

VENV_PY = "/home/hatch/workspace/weights-improvement/venv/bin/python"
SERVER_PY = VENV_PY if os.path.exists(VENV_PY) else sys.executable
BASE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "PLAN.md"), encoding="utf-8").read()


def validate(text):
    p = subprocess.Popen(
        [SERVER_PY,
         "/home/hatch/workspace/weights-improvement/weights/engine/"
         "wsplang_mcp_server.py"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True,
        cwd="/home/hatch/workspace/weights-improvement/weights")
    def send(obj):
        p.stdin.write(json.dumps(obj) + "\n"); p.stdin.flush()
    def read_id(want):
        for _ in range(50):
            line = p.stdout.readline()
            if not line:
                return None
            obj = json.loads(line)
            if obj.get("id") == want:
                return obj
    send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
          "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                     "clientInfo": {"name": "test-friccion",
                                    "version": "1"}}})
    read_id(1)
    send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    send({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
          "params": {"name": "validate_plan",
                     "arguments": {"text": text, "kind": "lateral"}}})
    resp = read_id(2)
    p.stdin.close()
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        p.kill()
    return json.loads(resp["result"]["content"][0]["text"])


def main():
    ok = validate(BASE)
    assert ok["valid"] and len(ok["present"]) == 17, ok
    variante = BASE.replace(
        "Presupuesto de bytes a igual coste:", "Bytes que viajan:")
    variante = variante.replace(
        "con umbral metrica_secundaria: dolores <= 15/100 y\n"
        "supervivencia >= 90% en el brazo corregido;",
        "umbral metrica_secundaria no aplica a correccion;")
    fric = validate(variante)
    missing = {m["check"] for m in fric["missing"]}
    print("plan tal cual:", ok["valid"], len(ok["present"]), "/17")
    print("variante equivalente: valid", fric["valid"],
          "missing", sorted(missing))
    assert not fric["valid"] and {"bytes", "metrica_secundaria"} <= missing
    print("FRICCION REPRODUCIDA: el contenido basta, el fraseo no")


if __name__ == "__main__":
    main()
