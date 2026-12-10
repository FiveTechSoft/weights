# Localización, composición y compilación en NanoGPT

Estas tres operaciones escriben checkpoints SafeTensors float32 que se pueden cargar con el NanoGPT del repositorio. La inferencia usa el modelo guardado con su atención, MLP y salida habituales. Los experimentos se ejecutaron en CPU el 28 de noviembre de 2026.

| Operación | Resultado en datos reservados |
| --- | --- |
| `repair_columns` | En un modelo de caracteres entrenado sobre Shakespeare, la neurona 60 de la última MLP permitió corregir el punto después de «Mr» en Austen. El modelo base acertó 0/122, el placebo 0/122 y el editado 122/122. Mantuvo 506/512 aciertos de control. La edición cambió 97 parámetros. |
| `compose_verified` | Aplicó 24 parches en 12 grupos. Tras cada grupo volvió a evaluar individualmente los aciertos anteriores y la tarea de control. El último checkpoint conservó los 684 aciertos de las tareas y los 64 de control. Una prueba que deshace la primera mejora durante la segunda edición rechaza el conjunto. |
| `compile_parity` | Infirió 12 reglas distintas a partir de siete observaciones por regla y escribió sus pesos sin donante ni gradientes. Sobre las 57 combinaciones restantes por regla, con los tokens en orden inverso, la base obtuvo 342/684, el placebo 318/684 y el modelo compilado 684/684. |

La tercera prueba usa un vocabulario estructurado de seis bits y un modelo preparado con espacios libres para instrucciones. La generalización comprobada abarca combinaciones inéditas de esos seis bits. La reparación de texto parte de un modelo entrenado normalmente. El usuario define el fallo mediante ejemplos y el motor elige dónde intervenir. El margen de preservación declarado para la reparación fue de dos puntos porcentuales.

Los paquetes de reparación también se pueden exportar y componer sobre checkpoints preentrenados. [Edición y reproducción en Qwen y MiMo](pretrained_edits.md)

## Reproducir

Desde la raíz del repositorio, instala `requirements-dev.txt`. El texto de Austen usado en el ensayo tiene SHA-256 `48e0522844402a86a3ea98f0947ba85ea54838db3c59022299298ed968a5a163`.

```sh
curl -fL https://raw.githubusercontent.com/GITenberg/Pride-and-Prejudice_1342/81db45c9c48c592f0b77f01fc59e677ad0a5634e/1342-0.txt -o /tmp/pg1342.txt
python lab/probes/verified_capabilities/run.py --out /tmp/wsp-acceptance --austen /tmp/pg1342.txt
```

La carpeta de salida debe ser nueva. Contiene los programas `.wspl`, sus entradas, los manifiestos, los modelos y los informes por operación. `--part symbolic` ejecuta solo compilación y composición. El plan recoge las pruebas fallidas anteriores, las particiones y los criterios fijados antes de cada medición. [Plan experimental](../lab/probes/verified_capabilities/PLAN.md) · [Resultados por tarea y huellas de los modelos](../lab/probes/verified_capabilities/RESULTS.json)

## Usar las operaciones

El argumento `--model` acepta un checkpoint o una carpeta con `model.safetensors`. Los tres pasos admiten `spec=<JSON>` y `out=<carpeta nueva>`. El programa necesita `budgets allow_write = true`. Las rutas relativas parten de la raíz del repositorio. El checkpoint de entrada conserva sus pesos. Una prueba de conducta fallida produce `report.json`, detiene el programa y devuelve un código distinto de cero. Un fallo de integridad o escritura aborta la publicación.

```text
experiment compile_and_replay:
budgets:
    allow_write = true
steps:
    step compile_parity spec=/tmp/wsp-acceptance/parity.json out=/tmp/new-compiled
    step compose_verified spec=/tmp/new-compiled/bundle.json out=/tmp/new-replayed
```

Guarda el ejemplo en `/tmp/replay.wspl` y ejecútalo con el modelo de entrada del experimento.

```sh
python -m engine.wsplang /tmp/replay.wspl --model /tmp/wsp-acceptance/symbolic-base.safetensors --run
```

**Reparación.** Cada ejemplo contiene `ids` (tokens de contexto) y `target` (siguiente token). El JSON contiene `discovery`, `heldout`, `preservation` y el patrón de tensores `tensor`. Para checkpoints antiguos sin metadatos añade `architecture` con `vocab`, `d`, `heads`, `layers`, `block`, `ff` y `bias`. El método `ablate` atenúa columnas y `targeted` prueba una dirección por columna obtenida de los errores. `conditional` ajusta una corrección dispersa en la última proyección MLP. `detector` selecciona una neurona de esa MLP y ajusta su entrada, sesgo y salida para activar la corrección en contextos parecidos. Estos dos últimos métodos requieren un objetivo de descubrimiento común y un conjunto independiente `sealed_preservation`. El detector requiere una MLP con sesgo. El candidato debe ganar al menos cinco puntos frente a base y placebo. `max_preservation_loss` admite `0` para exigir conservación de todos los aciertos y vale `0.02` por defecto.

**Composición.** El JSON contiene `schema: 1`, el SHA-256 del modelo en `source_sha256`, ejemplos de `preservation` y una lista ordenada `groups`. Cada grupo tiene `name`, `patches`, `examples`, `min_accuracy` y `min_gain` sobre la base. Los parches son `.weightpatch.json` del repositorio. Se comprueban el hash del tensor antes de cada cambio, el hash del delta y los presupuestos acumulados. Al terminar cada grupo, cualquier pérdida de un acierto anterior en las tareas aceptadas o de un acierto original en los controles rechaza el resultado. `compile_parity` genera un ejemplo portátil de este formato.

**Compilación.** El modelo debe declarar `parity_layout` versión 1. El JSON enumera `skills` con su `slot`, ejemplos de `discovery` y ejemplos `sealed`, además de los controles globales. El compilador resuelve el sistema booleano y exige una solución única. Comprueba que las combinaciones reservadas son distintas incluso cuando cambia el orden de los tokens. Compara el nuevo modelo recargado con la base, un placebo de la misma norma y la retirada de la nueva regla. Publica `model.safetensors`, `patches/`, `bundle.json` y `report.json` cuando se cumplen todos los criterios.

## Resultados negativos

La ablación de una columna en Shakespeare corrigió 7/128 errores frente a 1/128 del placebo. La diferencia de 4,69 puntos quedó por debajo del mínimo de cinco. Una dirección específica corrigió 34/381 en otra partición, frente a 12/381 del placebo, pero perdió 21/512 aciertos de control. En Austen, la corrección lineal dispersa quedó descartada durante la selección. Los datos reservados de Austen se usaron para comprobar el detector después de seleccionar su neurona y su intensidad. Estos resultados miden tareas concretas en NanoGPT. La extensión a otras arquitecturas y tareas de lenguaje abiertas sigue pendiente.
