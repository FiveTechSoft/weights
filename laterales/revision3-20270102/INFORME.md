# Tercera revisión externa WSPLang (2027-01-02): verificación y docs

**POSITIVO, todo con MCP** (`validate_plan` 17/17 válido antes de
medir; `validate_syntax` PASS sobre `revision3.wspl`; `round_status`
leído de scratch parcial —notas spec hasta 9.151, sin tests de ronda
ahí, declarado—; ronda 187 intacta, nada encolado, sin push).
Símil: el revisor vuelve a la casa y la describe bien, pero su foto
es de antes de que el niño se mudara: pide construir
`synthetic_learner_01.wspl` y ya existe, con etapas 2, 3 y 4 en
`main` (`a17ea35`). Lo que sí faltaba era contarlo en el README.

## Afirmación a afirmación (contra main descargado hoy, `a17ea35`)
- **Runtime 1.0.0 y ops nombradas: VERDADERO.** `peek`,
  `semantic_map`, `edit_column`, `edit_neurons`, `apply_patch`,
  `rollback_last`, `commit_manifest`, `compile_knowledge`,
  `bench_run`, `bench_compare`, `bench_table`, todas en README.
- **Identidad obligatoria en bench: VERDADERO.** Sha del modelo
  servido, del vector/LoRA, del binario y de la suite (README:470).
- **State Bridge Qwen3.5-0.8B 91 vs 89, PPL 31,060 vs 31,210:
  VERDADERO cifra a cifra** (`docs/state_bridge.md`:50, R²=0,7139).
  Matiz del propio doc: señal modesta, no significativa frente a
  base con N=100.
- **State Bridge TinyLlama 51 vs 59: VERDADERO** (R²=0,4834).
- **Frontera R²≈0,70: PARCIAL.** El doc la exige desde dos puntos
  (0,7139 funciona, 0,4834 daña); es hipótesis falsable, no ley.
- **Crear habilidad sin donante falló** (extrapolación, un gradiente,
  salto aprendido 0/7, fusiones de semillas, autodestilación=base):
  **VERDADERO** (README:349, «Not achieved»).
- **`delta_to_lora` transfiere y necesita donante: VERDADERO**
  (README:74).
- **NanoWSP / n-gram = tabla de consulta, no modelo de lenguaje:
  VERDADERO** (README:439 y 429, dicho por el propio repo).
- **Desajuste README 1.0.0 vs WSP-LANG.md 0.8.3: FALSO hoy.**
  `WSPLang.md` abre «# WSPLang 1.0.0»; 0.8.3 solo queda como entrada
  del changelog (línea 5137) y el fichero ya se renombró a
  `WSPLang.md` (main `3566623`).
- **Siguiente paso, construir `synthetic_learner_01.wspl`: YA HECHO.**
  Está en main con `_02` y `_03`; etapas 2-4 empujadas hoy hasta
  `a17ea35`. Su foto es anterior.
- **Veredicto central: VERDADERO con actualización.** Habilidad
  general sin donante y lenguaje abierto siguen sin demostrar; la
  cadena completa (descubrir símbolos, reglas no escritas, componer,
  retener, revisar) ya se demuestra en miniatura sintética.
- **Hueco real encontrado: el README no mencionaba el Synthetic
  Learner** (0 ocurrencias de `synthetic_learner`). Corregido abajo.

## Docs actualizadas (solo README, solo inserción)
Fila nueva en la tabla de estado tras «Creating a skill without a
donor» y subsección «Synthetic Learner: learning rules nobody wrote
(miniature)»: etapas 2-4 con cifras selladas (composición
99,7-100 %, memorización 0 %, revuelto ≤0,15 %, 304 B frente a
69.604 B; adaptación 95,8-100 %; retención 100 % en tres mundos,
20/20 semillas) y límites en el mismo párrafo: miniatura de alias
exactos, tokens de mundo/contexto dados, ley en módulos Python,
`.wspl` declara/protege y no escribe pesos, no es lenguaje abierto
ni habilidad general sin donante, etapas 5 (compilar a pesos) y 6
(lenguaje abierto) pendientes. Recount: README 123.857 → 125.892 B,
diff +17 líneas / −0 líneas; resto byte-idéntico, filas históricas
intactas.

## Límite sin maquillar
No se ha corrido experimento nuevo: las cifras citadas son las ya
selladas en los informes de etapas 2-4 en main, recountadas, no
remedidas aquí. La etapa 5 corría en paralelo al escribir esto y no
estaba en main (`a17ea35`); si entra después, la fila del README
deberá actualizarse con su cifra, no darse por hecha.

Staging: `push-revision3-20270102/`, 8 ficheros, 2 trozos, SHA-256
verificado, sin workflows ni `data/nanowsp_key.npz`. Sin push ni
commit: lo lanza el agente del chat.
