# Sudoku portado a WSP-Lang (2026-12-30)

**PARCIAL tras retorno y corrección, todo con MCP**
(`validate_plan` 17/17 antes de medir en plan y tres
correcciones; ronda 187 intacta, nada encolado, sin push;
repo intacto, todo en scratch).

Fácil: sí se puede portar la deducción a WSP-Lang, y el
programa es corto. Lo que no vive en el `.wspl` es el
solver entero: WSP-Lang programa pesos, no tiene op de
búsqueda ni bucles, así que la geometría de pares y la
búsqueda MRV quedan en un arnés Python declarado. El
modelo escrito en pesos deduce qué dígito falta; el arnés
le pregunta en cada celda forzada y no sustituye su
respuesta si falla.

## El código WSP-Lang (brazo portado, corrección 2)

```text
# Sudoku LLM en WSP-Lang (lateral 2026-12-30): crea un NanoWSP y
# escribe en sus pesos, en forma cerrada sin gradientes, la deduccion
# "que digito falta" (conjunto de pares presente -> digito).
# Brazo a: portado, pares verdaderos
experiment sudoku_llm_a:
    model: NanoWSP
    objective: program_sudoku_missing_digit_deduction_into_weights

    budgets:
        max_modified_weights = 200000
        target_parameter_fraction = 1.0
        max_delta_norm = 100.0
        allow_write = true

    steps:
        step init_architecture model=NanoWSP layers=2 d_model=64 heads=2 d_ff=128 vocab=100 seed=42 out=/home/hatch/workspace/weights-improvement/lateral-sudoku-wsplang-20261230/brazo-a/base.safetensors
        step imprint_batch file=/home/hatch/workspace/weights-improvement/lateral-sudoku-wsplang-20261230/brazo-a/pairs.json layer=1 eta=5.0 out=/home/hatch/workspace/weights-improvement/lateral-sudoku-wsplang-20261230/brazo-a/model.safetensors
```

`pairs.json`: 900 pares `{"prompt": "93286745=", "target":
"1"}` — los 8 dígitos presentes en los pares de la celda,
en orden barajado, y el que falta. 100 permutaciones por
dígito respuesta. Las preguntas selladas son permutaciones
nunca impresas (solape de prompts 0, comprobado).

## Cómo se usó el MCP (uso real, no solo validar)

Cliente propio por stdio contra
`engine/wsplang_mcp_server.py` con el venv del workspace
(`mcp_client.py`, evidencia en `mcp_evidence.json`):

1. `validate_plan` kind='lateral' sobre PLAN.md y cada
   PLAN-CORRECCION*.md **antes de medir**: 17/17 en los
   cuatro (la corrección 1 salió primero 15/17 y se
   corrigió la redacción del plan, no la puerta).
2. `server_info` y `round_status` de solo lectura
   (ronda 187 consistente, siguiente 188).
3. `check_program`, `compile_program` y `run_program`
   sobre el `.wspl` de cada brazo (portado, revuelto,
   base) en cada corrección: el MCP compiló y ejecutó el
   programa de verdad y escribió los modelos en scratch.

Hallazgo MCP/motor: con NanoWSP2, `run_program` devuelve
`ok=false` aunque los 2 pasos salen ok y el modelo se
escribe: el handler de `imprint_batch` espera
`condition_number` y NanoWSP2 devuelve
`unreg_condition`/`reg_condition`; `wsplang.py` formatea
`None` con `:.2f` y revienta al imprimir. Falso fallo
tras éxito real, en la línea de la auditoría de cierre
1.0. Propuesta en MCP-PROPUESTA.md, sin encolar.

## Serie retorno y corrección (misma puerta numérica)

| Pieza | Cambio | Sellado falta | 20 sudokus | run ok |
|---|---|---:|---:|---|
| Principal | contexto crudo fila+col+caja, NanoWSP2 | 78,0% | 0/20 (134/159 consultas) | no, bug impresión |
| Corrección 1 | codificación conjunto de pares | **100%** | **20/20 (1126/1126)** | no, bug impresión |
| Corrección 2 | arquitectura NanoWSP | 99,0% | 11/20 (815/825) | **sí** |
| Corrección 3 | eta 5→15 | — | — | no, write guard rechaza |

Controles en correcciones 1-2: revuelto 0%, base sin
imprint 0-1%, constante 10%; abstención fuera del mundo
100% (envoltura por tipo declarado, igual que en el
interrogado Python); determinismo idéntico. Bytes que
viajan corrección 1: 36.960 B (.wspl + pares), I=2,71 —
muy lejos de la regla Python de 8 B (I=8656): portar a
pesos cuesta pares y checkpoint (2,4 MB NanoWSP2,
324 KB NanoWSP), no viaja en 8 bytes.

Veredicto honesto: **PARCIAL**. La deducción portada a
pesos generaliza sellada (100% con NanoWSP2, 99% con
NanoWSP) y con NanoWSP2 resuelve los 20 sudokus vía
arnés; pero ninguna versión cruza todo a la vez: la que
resuelve 20/20 choca con el bug de impresión de
`run_program`, y la que ejecuta limpio tropieza en
1 de cada 100 consultas y solo cierra 11/20 sudokus.
Principal NEGATIVO, corrección 3 NEGATIVO por el guard.

Límite honesto: equivalente en la deducción «qué dígito
falta», no solver standalone en `.wspl`: geometría de
pares, candidatos y búsqueda MRV los hace el arnés
Python declarado; la abstención es de la envoltura por
tipo, no comprensión; los pares de imprint los genera la
ley conocida, no los descubre el modelo viviendo.
Siguiente sin encolar: arreglar el bug
`condition_number` en el motor (entonces la corrección 1
sería POSITIVA entera) u op de búsqueda en el lenguaje.
