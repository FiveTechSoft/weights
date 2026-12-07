# Inserción de conocimiento sin reentrenamiento — referencia externa y la frontera de generalización

Referencia externa (X, dic-2026) que valida la tesis central de este repo (escribir
conocimiento en pesos sin reentrenar, de forma quirúrgica y reversible) y que a la vez
señala un hueco real: la **generalización a paráfrasis**, que el MEMIT closed-form de este
repo **no** logra hoy.

> Honestidad: no se reproduce la referencia externa (requiere Qwen4-35B + una H200; no están
> en este entorno). Los números de este repo son mediciones previas (`results.md`), no
> benchmarks nuevos.

## 1. La referencia externa

Cuenta @QwenAIFans (no oficial), sobre `MubitLabs/Mubit-Qwen4-35B-A3B-NGram-Memory-512`:

- Sin reentrenar, **512 hechos nuevos** escritos en Qwen4-35B con un **parche de 9.74 MB**.
- Recall con la **frase original: 100 %**; **reformulado: 90.5 %**.
- El *merging* habitual ("apilar pesos") solo recuerda **68.4 %** y **rompe 4 capacidades** previas.
- **Borrar 50 hechos: 0.25 ms** (vs 94 s del enfoque contrario).
- Medido en **una H200, con entradas ficticias**.

## 2. Mapeo a lo que ya existe en el repo

| Pieza de la referencia | Equivalente en este repo (ops / resultados) |
|---|---|
| Insertar hechos sin reentrenar | `memit_imprint` / `cov_imprint` (MEMIT/EMMET), `imprint_batch` (Moore-Penrose), `imprint_corpus`, `imprint_association` |
| "Rompió 4 capacidades" (merging) | Preservación: `vicreg_preserve`, `assert_behavioral_drift`; requisito PPL-drift < 2.5 % (`results.md`) |
| Borrar 50 hechos en 0.25 ms | Patches `.weightpatch.json`: `apply_patch` / `rollback_last` / `list_patches` / `commit_manifest` |
| "NGram-Memory" | `.wspngram` (`docs/wspngram.md`): programas n-gram compilados a pesos sin gradientes |
| Inserción exacta e instantánea | `results.md` (144 asociaciones closed-form = 100 % fidelidad, placebo 0.7 %) |

## 3. El contraste honesto: la frontera de generalización

Esto **no** es una contradicción; es una diferencia real que conviene registrar:

- La **serie M-2 del repo** (MEMIT closed-form sobre un transformer real, `results.md`) guarda
  **72 hechos** al 50 % y es **102× más rápido** que 250 pasos de AdamW. **Pero** tiene una
  *frontera de inducción*: con **claves no vistas rinde al azar (5.4 % ≈ 1/19)**. Es
  **memorístico** — reproduce la naturaleza memorística del entrenamiento sobre hechos
  atómicos; no generaliza.
- La referencia externa afirma **90.5 % de recall reformulado**. Eso es **generalización a
  paráfrasis**, un objeto más difícil que memorizar clave-valor. Es decir, su método alcanza
  algo que el MEMIT closed-form actual de este repo **no** alcanza.

**Lectura:** la referencia valida el esqueleto (inserción quirúrgica + preservación + borrado
instantáneo + parche pequeño), y delimita el frente abierto: **cerrar la frontera de
generalización (paráfrasis / reformulaciones) sin perder la exactitud y la reversibilidad del
closed-form.**

## 4. Hipótesis / seguimiento (no ejecutada)

- **H1.** Una inserción closed-form regularizada en el **espacio de representaciones** (no solo
  clave-valor ortogonal) podría elevar el recall a paráfrasis por encima del azar manteniendo el
  borrado instantáneo. Medible con un probe de reformulaciones + placebo de misma norma.
- **H2.** El *merging* que "rompe 4 capacidades" es lo que `vicreg_preserve` /
  `assert_behavioral_drift` están para evitar: contrastar merging vs closed-form+preservación
  sobre el mismo set de capacidades previas.
- **Límite:** toda afirmación de conducta exige dev + placebo + conjunto sellado (`bench_compare`),
  no solo recall de memorización.

## 5. Referencias

- Tuit: `x.com/QwenAIFans/status/2129357334241828964`; modelo
  `MubitLabs/Mubit-Qwen4-35B-A3B-NGram-Memory-512`.
- Este repo: `engine/wsplang.py` (ops `memit_imprint` / `cov_imprint` / `imprint_batch` /
  `imprint_corpus` / `imprint_association` / `vicreg_preserve` / `compile_synthetic` /
  `assert_behavioral_drift`), `engine/wsplpatch.py` (patches / rollback), `docs/wspngram.md`,
  `results.md` (serie M-1/M-2/M-3; 144 asociaciones).
- Relacionado: `docs/wsp_vs_layer_looping.md` (tripwire y layer-looping).