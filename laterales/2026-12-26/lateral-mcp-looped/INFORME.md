# Mejora MCP preparada desde las propuestas acumuladas (2026-12-26)

Pieza 2 de «Lanza lateral looped y mejora MCP». El árbol
`weights` no se ha tocado (ronda 187 en curso): todo el trabajo
está en este scratch, sobre una copia del servidor, y el parche
queda listo para aplicar al cerrar la 187. Sin commit ni push.
SHA-256 de `weights/engine/wsplang_mcp_server.py` antes y
después, idéntico:
`a713f07ef7f3ed099000062dbbe0f13e664599c800dd1490d6d7493ade3100dc`
(`repo-server-sha256-before.txt`).

## Qué propuestas había

Recopiladas en scratch (15 ficheros):

| Fuente | Propuesta |
|---|---|
| `lateral-looped-wsp/MCP-PROPUESTA.md` (26) | 5 exigencias para laterales que revisen trabajo externo: licencia/procedencia y ejecutar o solo leer; afirmación del autor vs medido vs no reproducido; escala del ruido; coste por bucle hasta punto fijo; mecanismo dado o descubierto |
| `lateral-transpilador-pesos/MCP-PROPUESTA.md` (25) | checks `descripcion_viaja` y `coste_experiencias` |
| `lateral-diez-pasos/MCP-PROPUESTA.md` (25) | estado del optimizador y sus bits; coste de reloj de la fórmula (×168); suelo del verificador y alias de la partición; incidente stdio (solo llegó el initialize) |
| `lateral-diez-pasos/fase4/MCP-PROPUESTA4.md` | descripción desde cero o incremental dado checkpoint; coste en reloj y jacobianos; simular el optimizador sobre linealizado vs forma cerrada |
| `lateral-diez-pasos/fase5/MCP-PROPUESTA5.md` | semilla/orden como estado y bits; control de semilla alterada; retenido iid vs OOD compositivo |
| `lateral-diez-pasos/fase6/MCP-PROPUESTA6.md` | lo anterior más: suelo de descripción honesto (checkpoint comprimido, no FP32 crudo); curva hasta colapso al editar en flujo; qué se linealiza (logits vs probabilidades, error 90 %); hiperparámetros libres; que el mundo generalice antes de gastar la puerta; «dentro de 5 puntos» no trivial si ambos fallan |
| `lateral-diez-pasos/fase7/MCP-PROPUESTA7.md` | receta frente a literatura (grokking); curva OOD intermedia; anti-generalización bajo el azar como señal; etapa B bloqueada si la A no cruza |
| `lateral-diez-pasos/formulas/MCP-PROPUESTA.md` | coste de reloj (pinv 5,95 s vs 0,015 s); exacta bajo supuestos o aproximación; historial en bytes; que el mundo aprenda de verdad |
| `lateral-diez-pasos/fase8/MCP-PROPUESTA.md` | si la representación contiene la ley y escala/frecuencias elegidas; control que retire la estructura compositiva |
| `lateral-leer-datos/MCP-PROPUESTA.md` (25) | estructura dada o descubierta; bytes que viajan por brazo; presupuesto del brazo backprop; masa residual al truncar top-k |
| `lateral-cambio/MCP-MEJORA-PROPUESTA.md` (24) | `base_note` opcional con warning `base_note_stale` sin invalidar |
| `lateral-energia/MCP-MEJORA-PROPUESTA.md` (24) | control constante/igual bytes, checkpoint y umbral de métrica secundaria en modo lateral |
| `lateral-realizado/mcp-mejora-propuesta.md` (24) | constante, horizonte por tramos, candidatos emparejados |
| `lateral-diario/MCP-MEJORA-PREPARADA.md`, `lateral-fwem/mcp-mejora-propuesta.md` (22) | `validate_plan(kind="lateral")` con núcleo propio |
| Memoria (21) | `wsp_stats('*')` KeyError anotado sin arreglar |

Ya aplicadas antes de esta pieza, verificadas en el código
actual: `kind="lateral"` (ronda 166) y constante/checkpoint/
métrica secundaria (ronda 186, propuestas de energía y
realizado en su parte de constante). El núcleo lateral vigente
tiene 17 comprobaciones; el de ronda, 83.

## Decisión de diseño: perfiles condicionales, no rosario universal

Casi todas las exigencias nuevas solo aplican a un tipo de
lateral. Exigirlas a todas rompería planes internos honestos:
medido sobre los 14 planes del 25/26, «licencia» aparece en
1/14, estructura dada/descubierta en 3/14, suelo de referencia
en 1/14, coste por bucle en 1/14. Y convertiría validate_plan
en el rosario de palabras clave que la ronda 185 ya corrigió.

Por eso, en `validate_plan(kind="lateral")`:

- **`profile`** opt-in, combinable por comas, añade
  comprobaciones obligatorias según el tipo de lateral.
  Perfil desconocido o perfil con `kind="round"` = error
  limpio, como el `kind` inválido.
- **Cuatro warnings universales** sin invalidar, para la parte
  que toda lateral debería considerar.
- **`base_note`** con warning de obsolescencia sin invalidar.
- Sin perfil y sin base_note, el veredicto es exactamente el
  de antes: los 14 planes reales del 25/26 siguen válidos
  17/17 (evidencia `planes-reales-despues.json`), ahora con
  2–4 warnings cada uno que nombran lo que no declararon.

## Qué cambia, herramienta a herramienta

### `validate_plan(text, kind="round", profile="", base_note="")`

Perfiles (36 comprobaciones condicionales en total, con
deduplicación entre perfiles):

- **`externo`** (6, propuesta looped entera):
  `licencia_procedencia`, `ejecucion_o_lectura`,
  `afirmacion_vs_medido`, `escala_ruido`,
  `coste_inferencia_bucle`, `mecanismo_dado_o_descubierto`.
  El PLAN real de lateral-looped-wsp ya lo cumple entero
  (válido con `profile="externo"`, medido).
- **`formula`** (10): `descripcion_viaja`, `coste_reloj`
  (incluye jacobianos recalculados), `estado_optimizador`,
  `descripcion_incremental`, `simulacion_vs_forma_cerrada`,
  `suelo_descripcion`, `que_se_linealiza`,
  `hiperparametros_libres`, `exacta_o_aproximacion`,
  `historial_bytes`.
- **`entrenamiento`** (8): `estado_optimizador`,
  `semilla_orden_estado`, `control_semilla_alterada`,
  `retenido_tipo`, `suelo_referencia` (incluye alias de la
  partición y anti-generalización bajo el azar),
  `curva_intermedia`, `receta_literatura`, `etapa_bloqueada`.
- **`comparacion`** (8): `descripcion_viaja`,
  `bytes_por_brazo`, `coste_experiencias`,
  `presupuesto_brazo_comparacion`, `masa_residual`,
  `emparejados`, `horizonte_tramos`,
  `estructura_dada_o_descubierta`.
- **`edicion`** (4): `curva_colapso`, `escala_ruido`,
  `control_sin_estructura`, `estructura_dada_o_descubierta`
  (con escala/frecuencias elegidas).

Warnings universales en modo lateral (no invalidan, y no se
duplican si el perfil ya las exige): `descripcion_viaja`,
`coste_reloj_experiencias`, `estructura_dada_o_descubierta`,
`suelo_referencia_no_trivial`. Más `base_note_stale`
(con `declared` y `current`) si `base_note="9.N"` quedó atrás
de `_last_spec_note()`.

La respuesta gana las claves `profile` y `warnings` siempre
(en ronda: `[]` y `[]`); `ok/valid/kind/present/missing/chars`
no cambian de significado.

Medido contra planes reales con su perfil natural, las
ausencias son las que las propuestas denunciaban, p. ej.
formulas/PLAN con `profile="formula"` carece de
descripcion_viaja, descripcion_incremental, suelo_descripcion,
que_se_linealiza, exacta_o_aproximacion e historial_bytes;
leer-datos con `comparacion` carece de bytes_por_brazo,
coste_experiencias, presupuesto_brazo_comparacion,
masa_residual, emparejados y horizonte_tramos.

### `wsp_stats` / `wsp_rows` / `wsp_delta`

- `tensor` debe ser nombre exacto: un glob (`*`, `blk.*`)
  devuelve error limpio con pista (`wsp_tensors` lista nombres,
  `wsp_diff` acepta `*`) **sin lanzar el subproceso**, luego sin
  consumir presupuesto. Antes: `KeyError: '*'` con traceback de
  wsp.py (reproducido en la copia con
  `data/loop_control_vector.gguf`).
- Tensor ausente: el KeyError del subproceso se convierte en
  `tensor no encontrado en el GGUF: X` con pista, sin traceback.
- `ev`/`d` fuera de `rows|cols` y `k < 1`: error limpio antes
  de lanzar nada.

Ninguna otra herramienta cambia. No se añaden herramientas
(siguen 27).

## Descartado y por qué

- **Exigencias universales obligatorias**: descartadas por la
  medición de arriba (1–3 de 14 planes); entran como perfiles
  opt-in + warnings. La cadena puede endurecer un perfil a
  obligatorio en su ronda si lo decide.
- **Incidente stdio (diez-pasos)**: no es del servidor.
  Reproducido: con stdin abierto hasta responder, initialize +
  notifications/initialized + tools/call + tools/list responden
  1, 2, 3 (`stdio-open.jsonl`); cerrando stdin al instante se
  pierde la última petición en FastMCP (`stdio-before.jsonl`:
  solo ids 1 y 2). Arreglarlo exigiría sustituir el transporte
  de FastMCP, fuera de alcance; queda test de regresión stdio
  que mantiene stdin abierto, y la lección: el cliente no debe
  cerrar stdin antes de la respuesta.
- **Anti-generalización y jacobianos como checks separados**:
  plegados como agujas en `suelo_referencia` y `coste_reloj`;
  son la misma declaración, no otra.
- **Control constante «o a igual bytes» por separado**
  (energía): ya cubierto entre `constante` y `bytes` del
  núcleo desde la 186; no se duplica.

## Tests: antes y después

Sobre copia mínima del repo en `repo-copy/` (engine, programs,
challenges, retos, docs, journal, lab/runs/cc, rig_runs,
WSP-LANG.md, wsp.py y la suite copiada; nombres de tests de
ronda como ficheros vacíos para `round_status`):

- Antes (servidor original): suite copiada
  `tests/test_wsplang_mcp_server.py` → **27 passed**.
- Después (servidor modificado): suite copiada + tests propios
  `test_mcp_looped.py` (12 tests, 5 subtests de perfiles) →
  **39 passed, 5 subtests passed** (`tests-despues.log`).
  Los 27 originales pasan sin tocarlos: no hay regresión.
- Ruff sobre el servidor modificado: los mismos 15 avisos
  preexistentes que sobre el original, ninguno nuevo
  (con las reglas por defecto de ruff en scratch; la puerta
  del repo es `ruff check scripts tests`).

Los tests propios cubren: base lateral sigue válido con sus
4 warnings; cada perfil exige sobre la base y se cumple con su
extra; perfiles combinados sin duplicar
`estado_optimizador`; perfil desconocido y en ronda; warnings
sin duplicar obligatorias; `base_note_stale` sin invalidar
(mock de `_last_spec_note`); esquema en ronda; glob en
stats/rows/delta sin subproceso; ev/d/k inválidos; tensor
ausente sin traceback; stdio completo.

## Evidencia en este scratch

- `mcp.patch` — diff unificado contra
  `engine/wsplang_mcp_server.py` actual (369 líneas,
  +294/−12). Verificado: aplica con `git apply` sobre
  copia prístina del original y el resultado coincide byte a
  byte con la copia modificada (`verify/`).
- `repo-copy/engine/wsplang_mcp_server.py` — copia modificada.
- `original/wsplang_mcp_server.py` — copia prístina de partida.
- `test_mcp_looped.py`, `tests-despues.log`,
  `planes-reales-despues.json`, `stdio-before.jsonl`,
  `stdio-open.jsonl`, `repo-server-sha256-before.txt`.

## Cómo aplicar al cerrar la ronda 187

1. Confirmar que la 187 cerró y el árbol está libre; si el
   servidor cambió desde el SHA de arriba, trasplantar el
   parche sobre el nuevo head y reverificar (no aplicar a
   ciegas).
2. En la raíz del repo: `git apply <scratch>/mcp.patch`
   (o `git apply --check` primero).
3. Llevar los tests propios a `tests/test_wsplang_mcp_server.py`
   adaptando el import (allí el servidor se importa de
   `engine/` y el GGUF de prueba es
   `data/loop_control_vector.gguf`, ya en el repo), o como
   fichero nuevo si la cadena lo prefiere.
4. Correr la suite del MCP y la completa, ruff según la
   puerta del repo, y documentar `profile`/`base_note` en
   `WSP-MCP-SETUP.md` junto a `validate_plan`.
5. Push proactivo como siempre, excluyendo
   `data/nanowsp_key.npz`; nada encolado: la cadena decide si
   algún perfil pasa a obligatorio en rondas futuras.
