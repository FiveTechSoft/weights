# Propuesta MCP desde lateral-sudoku20 (2026-12-30)

Friccion vivida: `validate_plan` 17/17 a la primera con
el venv; con python3 del sistema el servidor muere al
importar (ya anotado en laterales anteriores).

Propuesta sin encolar: herramienta `sealed_probe` que,
dado un mundo declarado y N, genere N casos sellados con
solucion unica verificada por oraculo (hashes distintos
comprobados), los entregue al artefacto sin la solucion
y devuelva exactitud por caso y total, controles revuelto
y constante con los mismos bytes, y determinismo en
repeticion. Asi «ponlo a prueba con 20» seria una llamada
MCP con puerta, no un experimento a mano cada vez.
