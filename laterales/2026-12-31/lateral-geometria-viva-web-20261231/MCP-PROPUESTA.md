# Propuesta MCP (geometria viva, 2026-12-31)

Uso real: `validate_plan` kind='lateral' 17/17 antes de medir
en PLAN.md y en PLAN-CORRECCION.md, mas `server_info` y
`round_status` de solo lectura, por stdio con el venv.

Friccion observada: `validate_plan` acepta una medida de
relaciones geometricamente falsa (cuerdas paso 5 todas
iguales) sin avisar; el error solo aparecio al medir la base
dada. Propuesta: herramienta `check_measure_on_base` que,
dado un plan con base dada/techo declarado, exija que toda
metrica de la puerta se evalue tambien sobre la base y
avise si la base no cruza su propio umbral (medida imposible
detectada antes de gastar el experimento). Segunda
propuesta: `validate_plan` podria pedir declarar la
representabilidad (la familia de rasgos contiene la ley
oculta declarada) cuando el plan declara ambas.
