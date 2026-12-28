"""Tests de contrato propuestos (paso 1 auditoria 2026-12-28).
Simulan el contrato ANTES (codigo remoto 4d0d000, leido) y DESPUES
(correccion minima propuesta) sin importar el repo. Al aplicar en
repo, sustituir simulacion por CLI/API/MCP reales."""
BAD = {"error", "security_rejection", "assertion_failed", "guard_failed"}

def antes_plan(errors): return 0                      # wsplang.py:2976-78
def despues_plan(errors): return 1 if errors else 0   # = run_program_text plan
def antes_exit(statuses): return 1 if any(s in BAD for s in statuses) else 0
def despues_exit(statuses, allow_stubs=False):
    bad = BAD | {"skipped_after_failure", "skipped_by_guard"}
    for s in statuses:
        if s in bad or s.startswith("skipped ("): return 1
        if s == "stub_result" and not allow_stubs: return 1
    return 0
def antes_stub_cli(): return 0   # forbid_stubs False por defecto en CLI
def despues_stub_cli(): return 1 # forbid por defecto como API

CASOS = [
 ("plan invalido", antes_plan(["e"]), despues_plan(["e"]), 1),
 ("plan valido (control constante)", antes_plan([]), despues_plan([]), 0),
 ("stub sin autorizar", antes_exit(["stub_result"]), despues_exit(["stub_result"]), 1),
 ("stub autorizado", antes_exit(["stub_result"]), despues_exit(["stub_result"], True), 0),
 ("skipped protocolo", antes_exit(["skipped (non-interactive op: confirm)"]),
  despues_exit(["skipped (non-interactive op: confirm)"]), 1),
 ("ok", antes_exit(["ok"]), despues_exit(["ok"]), 0),
 ("error", antes_exit(["error"]), despues_exit(["error"]), 1),
]
if __name__ == "__main__":
    falsos_antes = sum(1 for _, a, _, esp in CASOS if a != esp)
    falsos_despues = sum(1 for _, _, d, esp in CASOS if d != esp)
    for n, a, d, esp in CASOS: print(f"{n}: antes={a} despues={d} esperado={esp}")
    print(f"falsos exitos antes={falsos_antes} despues={falsos_despues}")
    assert falsos_despues == 0 and falsos_antes == 3
