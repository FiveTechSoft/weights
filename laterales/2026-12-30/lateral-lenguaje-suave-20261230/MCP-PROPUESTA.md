# Propuesta MCP desde lenguaje suave (2026-12-30)

Uso real: `validate_plan` kind='lateral' 17/17 antes de
medir en PLAN.md y PLAN-CORRECCION1-4, mas `server_info`
y `round_status` de solo lectura, por stdio con el venv
del workspace. Ronda 187 intacta, nada encolado, sin push.

Friccion medida: el plan declara tau calibrado, pero
ninguna herramienta MCP puede ver que el brazo B leia la
posterior sin calibrar por un defecto de ligadura en el
codigo del experimento; el defecto se encontro leyendo
el codigo, no por la puerta. Propuesta sin encolar:
`validate_plan` podria pedir declarar el control de
defecto de brazo (que cada brazo lee de verdad el
artefacto que declara, p. ej. sonda que cambia solo el
parametro calibrado y exige que la salida cambie), como
ya se declara control_revuelto. Candidato, la cadena
elige; no aplicado al servidor en esta pieza.
