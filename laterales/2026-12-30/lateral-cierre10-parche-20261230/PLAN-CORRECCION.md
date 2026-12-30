# Correccion parche cierre 1.0 (2026-12-30)

Principal: falsos exitos 3->0, MCP ok=false, esquemas 109/109,
pyproject 1.0.0, ruff limpio; pero suite 18 failed/3019 passed.
Causa medida: cambiar el defecto global de extract_budgets
(forbid_stubs False->True) rompe planes/manifiestos historicos y
tests que ejercitan handlers stub sin autorizacion (15 de 18);
schema train mueve missing/unknown de run a validate (2 tests
esperaban el error en run); require usa why= no recogido (1);
test_record_v6 exige historia git ausente en clon somero
(preexistente, clausula 5 lo declara).

Retorno al ultimo positivo (sondas) y una correccion: la CLI
inyecta forbid_stubs=true si el programa no lo declara (como ya
hacia la API run_program_text), sin cambiar el defecto de
extract_budgets ni planes historicos; require admite why=;
tests de train actualizados al nuevo contrato (error en validate,
antes que en run). Misma puerta de PLAN.md sin mover: falsos
exitos 3->0, valido 0, stub autorizado permitido, 109/109,
versiones 1.0.0, suite verde salvo artefactos declarados uno a
uno, ruff limpio, parche aplicable, determinismo 2/2.
Todo MCP validate_plan antes de medir, ronda 187 intacta,
nada encolado, sin push.
