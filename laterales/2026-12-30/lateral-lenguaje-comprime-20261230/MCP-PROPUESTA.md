# Propuesta MCP desde esta lateral (2026-12-30)

Uso real: `validate_plan` kind='lateral' 17/17 en PLAN.md
y en PLAN-CORRECCION.md antes de medir, más `server_info`
y `round_status` (ronda 187 consistente) de solo lectura.

Fricción encontrada: la puerta principal declaraba una
regla de elección entre brazos (mayor I) que podía elegir
un brazo que incumple otra cláusula de la misma puerta
(sellado >= 40%). `validate_plan` la dio por válida; el
defecto era del plan, no del servidor, pero el servidor
podría avisar.

Propuesta: en `validate_plan`, si el texto declara a la
vez una regla de elección por máximo de una métrica
(«mayor I», «mejor brazo») y umbrales sobre otra métrica,
devolver un aviso no bloqueante: la elección por máximo
puede escoger un brazo que incumpla el umbral; fijar el
candidato antes de medir o declarar la elección solo
entre brazos que crucen todas las cláusulas. Con test:
plan con elección por máximo + umbral ajeno avisa; plan
con candidato fijado no avisa.

Sin tocar el repo en esta lateral; aplicar solo si la
cadena elige, con tests, al cerrar la ronda 187 junto al
parche MCP ya verificado.
