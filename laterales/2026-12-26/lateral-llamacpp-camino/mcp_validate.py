import json, subprocess, sys
plan = """Lateral: codigos elaborados por capas en un modelo real pequeno leido con el MCP.
Mundo: Qwen2.5-0.5B safetensors local, sin entrenar, solo lectura de pesos.
Brazos: capa baja, capa media, capa alta; control constante; control revuelto (permutar filas de embedding); pieza apagada reproduce la base cifra a cifra.
Metrica held-out: intercambiabilidad de tokens alias en contexto, accuracy de vecino mas cercano por capa en parejas nunca usadas para definir los alias; umbral numerico >= 90% en capa alta y >= 20 puntos sobre capa baja; metrica secundaria bytes que viajan <= 4096 para el codigo destilado.
Constante: accuracy del brazo constante <= 10%. Checkpoint: results.json por capa. OOD: parejas de alias no vistas en la definicion.
"""
reqs = [
 {"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"lateral-llamacpp","version":"1"}}},
 {"jsonrpc":"2.0","method":"notifications/initialized"},
 {"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"validate_plan","arguments":{"text":plan,"kind":"lateral"}}},
]
p = subprocess.run([sys.executable, "/home/hatch/workspace/weights-improvement/weights/engine/wsplang_mcp_server.py"],
                   input="\n".join(json.dumps(r) for r in reqs), capture_output=True, text=True, timeout=60,
                   cwd="/home/hatch/workspace/weights-improvement/weights")
print(p.stdout[-3000:])
print("STDERR:", p.stderr[-500:])
