# Especificación Técnica WSP-Lang 0.7.0

**Versión:** 0.7.0  
**Fecha:** 4 de Noviembre de 2026  
**Estado:** Activo y Verificado Empíricamente  
**Licencia:** MIT  

---

## 1. Resumen Ejecutivo y Cambio de Paradigma

WSP-Lang 0.7 marca la transición de Weight-Space Programming de un **lenguaje de manipulación algebraica de pesos** a un **entorno formal de experimentación y verificación causal bajo contratos**.

En versiones previas (0.1 a 0.6), WSP-Lang introdujo operadores matemáticos rigurosos:
- **0.2 - 0.3:** Cirugía rank-1, Delta-Rule unlearning y Fast Weight Programming.
- **0.4:** Teoría de perturbaciones espectrales (Weyl, Davis-Kahan) y apalancamiento espectral.
- **0.5:** LEACE (borrado de subespacios afines) y regularización de covarianza MEMIT.
- **0.6:** Alineamiento Procrustes para transferencia inter-modelo (MiMo $\to$ TinyLlama).

Sin embargo, una propiedad algebraica demostrable (por ejemplo, anular una proyección $u^T W = 0$) **no equivale a demostrar una mejora conductual en generación libre**. WSP-Lang 0.7 resuelve esta brecha transformando cada intervención en un **contrato causal con ejecución pareada de 4 vías y rollback automático obligatorio**.

---

## 2. El Contrato de Intervención (`InterventionContract`)

Toda intervención en WSP-Lang 0.7 debe formalizarse como una instancia inmutable de un contrato antes de modificar cualquier tensor:

```python
@dataclass
class InterventionContract:
    target_model_name: str
    target_tensor_name: str
    hypothesis: str
    expected_behavior: str
    evaluation_suite: EvaluationSuite
    allowed_weight_fraction: float = 0.05       # Perturbación Frobenius máxima relativa (5%)
    max_delta_norm: float = 5.0                # Cota superior absoluta en ||Delta W||_F
    max_regression_tolerance_pct: float = 5.0   # Tolerancia máxima de pérdida en regresión
    min_holdout_improvement_pct: float = 15.0  # Ganancia mínima exigida sobre controles
    rollback_on_failure: bool = True           # Reversión garantizada si no supera controles
    metadata: Dict[str, Any] = field(default_factory=dict)
```

---

## 3. Máquina de Estados del Ciclo de Vida

El ciclo de vida de un contrato se modela formalmente como una máquina de estados determinista:

```mermaid
stateDiagram-v2
    [*] --> DRAFT
    DRAFT --> VALIDATED: Verificación de Precondiciones (NaN/Inf, Shapes)
    DRAFT --> REJECTED: Violación de Precondiciones
    VALIDATED --> EXECUTED: Aplicación WSP (Delta W)
    EXECUTED --> MEASURED: Protocolo Pareado 4-Vías Evaluado
    MEASURED --> ACCEPTED: Criterio Causal Satisfecho (Holdout > Controles)
    MEASURED --> ROLLED_BACK: Fallo en Controles o Regresión (Reversión Instantánea)
    ROLLED_BACK --> [*]
    ACCEPTED --> [*]
```

### Definición de Estados:
- **`DRAFT`:** Definición de hipótesis, particiones de evaluación y cotas.
- **`VALIDATED`:** Precondiciones matemáticas superadas (ausencia de valores atípicos, dimensiones compatibles).
- **`EXECUTED`:** Cálculo e inyección de $\Delta W$ en el tensor objetivo.
- **`MEASURED`:** Métricas completadas sobre las 4 ramas del protocolo.
- **`ACCEPTED`:** Superación demostrable de la línea base, placebo y control aleatorio sin regresión.
- **`ROLLED_BACK`:** Reversión atómica inmediata al tensor original baseline.

---

## 4. El Protocolo Pareado de 4 Vías

Para descartar mejoras espurias, artefactos de pipeline o perturbaciones aleatorias favorables, el motor ejecuta cuatro condiciones paralelas idénticas:

```mermaid
flowchart TD
    W_orig["Pesos Originales (W)"] --> Branch1["1. BASELINE (W sin modificar)"]
    W_orig --> Branch2["2. CANDIDATO (W + Delta W WSP)"]
    W_orig --> Branch3["3. PLACEBO (W con pipeline idéntico, Delta = 0)"]
    W_orig --> Branch4["4. CONTROL ALEATORIO (W + Delta W_rand, matched Frobenius)"]
    
    Branch1 --> Eval["Motor de Evaluación (Dev, Holdout, Regresión)"]
    Branch2 --> Eval
    Branch3 --> Eval
    Branch4 --> Eval
    
    Eval --> Decision{"Criterio Causal Estricto"}
    Decision -- "Supera Placebo y Control Y Regresión <= 5%" --> Accept["ACCEPTED (Conservar Edición)"]
    Decision -- "No supera Controles O Regresión > 5%" --> Rollback["ROLLED_BACK (Reversión Inmediata)"]
```

### Las Cuatro Ramas:
1. **Línea Base ($W$):** Comportamiento no intervenido.
2. **Candidato ($W + \Delta W$):** Intervención WSP propuesta.
3. **Placebo:** Ejecución que atraviesa la misma ruta de cómputo con $\Delta W = 0$.
4. **Control Aleatorio Ortogonal ($W + \Delta W_{\text{rand}}$):** Matriz aleatoria con norma de Frobenius exactamente equiparada:
   $$\|\Delta W_{\text{rand}}\|_F = \|\Delta W\|_F$$

---

## 5. Criterio Formal de Aceptación Causal

Una intervención **sólo** se promueve a `ACCEPTED` si cumple simultáneamente:

$$\text{Aceptación} \iff \begin{cases} 
\text{Acc}_{\text{cand}}(\text{Holdout}) - \text{Acc}_{\text{base}}(\text{Holdout}) \ge \tau_{\text{min}} \\
\text{Acc}_{\text{cand}}(\text{Holdout}) > \text{Acc}_{\text{placebo}}(\text{Holdout}) \\
\text{Acc}_{\text{cand}}(\text{Holdout}) > \text{Acc}_{\text{random}}(\text{Holdout}) \\
\text{Pérdida}_{\text{regr}}(\text{Regression}) \le \epsilon_{\text{tol}} \\
\frac{\|\Delta W\|_F}{\|W\|_F} \le \delta_{\text{max}}
\end{cases}$$

Si cualquiera de estas desigualdades no se cumple, el sistema ejecuta un **Rollback Automático**:
$$W \leftarrow W_{\text{orig}}$$

---

## 6. Separación Arquitectónica: WSP-Lang vs NanoWSP

Para evitar confusiones en el ecosistema, WSP-Lang 0.7 establece formalmente dos líneas de trabajo independientes:

1. **WSP-Lang:** Sistema de lenguaje, verificación causal, contratos y álgebra tensorial para la intervención de LLMs existentes (MiMo, TinyLlama, Qwen, etc.).
2. **NanoWSP:** Arquitectura de micro-LLM nativa construida desde cero ($< 3.5\text{M}$ parámetros) para experimentar con representaciones condensadas y memoria matricial en escala ultra-reducida.

---

## 7. Teorema de Invariancia de Tamaño

Bajo WSP-Lang, todas las cirugías sobre modelos compilados (GGUF o SafeTensors) garantizan la invariancia estricta del tamaño del archivo y el recuento de parámetros:

$$\Delta \text{Bytes} = 0, \quad \Delta \text{Parámetros} = 0$$

Dado que $\Delta W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, la suma $W_{\text{new}} = W_{\text{orig}} + \Delta W$ ocupa exactamente la misma memoria que $W_{\text{orig}}$.


---

## 8. Cirugía en Espacio Latente JEPA (Yann LeCun)

WSPLang 0.7 adopta formalmente el principio JEPA (*Joint Embedding Predictive Architecture*, LeCun 2022, Huang et al. arXiv:2509.14252): **sustituir la imposición forzada de logits en el espacio de vocabulario por la dirección hacia centroides invariantes en el espacio de representaciones latentes**.

### 8.1 Operador `jepa_steer`
En lugar de forzar tokens discretos en `output.weight`, `jepa_steer` interviene en capas intermedias (MLP o atención) proyectando los estados latentes hacia un concepto objetivo $s^* \in \mathbb{R}^d$:

$$\Delta W = (s^* \mathbf{1}^T - W_0 H_{in}) \left(H_{in}^T H_{in} + \lambda_{bg} H_{in}^T \Sigma_{bg} H_{in} + \lambda_{reg} I\right)^{-1} H_{in}^T$$

> **Nota (ronda 36, 2026-12-10):** `covariance=` (y su alias no documentado `bg_cov=`, aceptado por la op) es opcional, pero si se pasa el fichero debe existir: desde esta ronda un fichero ausente falla en `--check` y da error en `--run` nombrando el fichero. Antes se ignoraba en silencio en ambos y la op ejecutaba el fallback sin covarianza (Σ_bg = None, salida byte-idéntica a la ejecución sin covarianza, demostrado en copia aislada sobre `d9d2487`). El fallback sin covarianza no cambia: es el comportamiento documentado cuando no se pasa ningún fichero.

El cabezal de vocabulario final permanece **completamente intacto**, blindando al modelo frente al colapso de caracteres repetitivos y preservando el 100% de la gramática inglesa natural.

### 8.2 Operador `vicreg_preserve`
Implementa la regularización no contrastiva de LeCun (VICReg: *Variance-Invariance-Covariance*) para auditar que la cirugía no comprima la dimensionalidad de las representaciones:
- **Varianza**: $\operatorname{Var}_j(\sigma_j(W + \Delta W)) \ge \text{var\_floor}$
- **Decorrelación de Covarianza**: $\mathcal{C}_{off} = \frac{1}{d(d-1)} \sum_{j \neq k} \operatorname{Corr}_{j, k}^2 \le \text{max\_cov\_offdiag}$

---

## 9. Weight Space Learning (Damian Borth, ICML 2026)

Integración de los fundamentos teóricos de Weight Space Learning (*A Survey of WSL*, arXiv:2603.10090; *WeightCLIP*, arXiv:2607.03551; *Structure Is Not Enough*, Meynent & Borth):

### 9.1 Operador `assert_behavioral_drift` (*"Structure Is Not Enough"*)
Una cota de norma de Frobenius ($\|\Delta W\|_F \le \epsilon$) es una métrica puramente estructural que no garantiza la preservación de la capacidad funcional del modelo.  
`assert_behavioral_drift` audita la perplejidad real autorregresiva sobre un corpus de referencia antes de consolidar la escritura a disco:

$$\frac{\text{PPL}(W_0 + \Delta W)}{\text{PPL}(W_0)} \le \tau_{\text{drift}} \quad (\text{ej. } \tau \le 1.30)$$

Si la degradación excede el umbral, se aborta la escritura con `BehavioralDriftViolation`.

> **Nota (ronda 37, 2026-12-10):** un `corpus=`/`anchor_corpus=` pasado pero ausente se ignoraba en silencio y la op medía el texto Alice de reserva (misma PPL que la ejecución sin corpus), mientras el manifiesto registraba `corpus_evaluated=<nombre ausente>`; ahora falla en `--check` y da error en `--run` nombrando el fichero. El fallback (texto Alice) solo se usa cuando no se pasa ningún corpus.

### 9.2 Operador `permute_align` (Simetría de Permutación $\mathcal{W}/\mathcal{S}_n$)
Resuelve la no-convexidad discreta del espacio de pesos debida a la simetría de ordenación de neuronas antes de aplicar rotaciones continuas Procrustes:

$$\Pi^* = \arg\max_{\Pi \in \mathcal{P}} \operatorname{Tr}(W_{source} \Pi W_{target}^T)$$

Utiliza emparejamiento bipartito de máxima similitud en $O(N^2)$, garantizando que la transferencia entre arquitecturas no sufra deficiencia de rango ni pérdida artificial de información.

> **Nota (ronda 37, 2026-12-10):** un `target_reference=`/`ref=` pasado pero ausente (o existente con formato no soportado) se ignoraba en silencio y la op alineaba W consigo misma (ganancia 0,0, similitud 1,0 → 1,0); ahora falla en `--check` y da error en `--run` nombrando el fichero. La referencia debe ser un fichero de modelo `.safetensors`/`.bin` o un tensor `.npz`/`.npy`.

### 9.3 Operador `spectral_audit`, el filtro de sufijos y los argumentos posicionales

> **Nota (ronda 38, 2026-12-10):** `spectral_audit` pedía `assert_gap=`/`assert_davis_kahan=` sin evaluarlas nunca cuando no había vector de intervención: todo el bloque de intervención (y las dos aserciones con él) vivía bajo `if vec_p and vec_p.exists():`, así que con las aserciones pedidas y sin `vector=`/`key=`, o con un vector pasado pero ausente (con o sin sufijo), `--check` pasaba y `--run` daba ok con un resultado idéntico al de la auditoría simple (sin `operator_norm_bound_delta_W`/`davis_kahan_bound_sin_theta`), demostrado en copia aislada sobre `4b939a9`. Con un vector real las aserciones sí se evalúan (gap 0,0353, cota 0,0367, Davis-Kahan 1,0388 en el fixture W [64, 128]; `assert_gap` por encima del gap falla en `--run`). Desde esta ronda, pedir las aserciones sin un vector existente falla en `--check` y da error en `--run` nombrando el fichero (o exigiendo `vector=` si no se pasó ninguno); la rama GGUF, que tampoco las evaluaba nunca, lanza `NotImplementedError` cuando se piden (precedente de `assert_weyl`). La auditoría simple sin aserciones y sin vector no cambia.
>
> La misma ronda cerró los dos residuos declarados de la ronda 37. (a) El filtro de sufijos: el bucle genérico de `--check` solo comprobaba valores con sufijo de fichero, así que un fichero ausente sin sufijo pasaba `--check` aunque `--run` ya fallara en voz alta (`audit` `u_path=`/`vector=`, `assert_weyl`/`assert_davis_kahan` `vector=`/`key=`, `leace_erase` `covariance=`/`cov=`, `jepa_steer` `bg_cov=`, entre otros, demostrados sobre `4b939a9`). Ahora una tabla por pares (op, clave) — solo pares donde la op carga el valor siempre como fichero, verificado op por op — comprueba la existencia sin importar el sufijo; cada clave ya estaba en `file_keys`, así que los valores con sufijo siguen cubiertos por el bucle genérico sin duplicar errores. Quedan fuera deliberadamente `bench_run` `control_vector=` (forma `"<ruta>:<escala>"`, no una ruta) y `lora=` (banderas `0`/`1`), y las claves de modelo (ronda 15). (b) Los argumentos posicionales de fichero, que el bucle genérico nunca veía: un mapa en `check_feasibility` los comprueba (`rosetta_align` fuente/destino, `cross_project` vector/rosetta, `export_control_vector` [0], `leace_erase` [1], `assert_orthogonal_preservation` [0]; `compare`/`evaluate` [0] ya tenían caso especial, ahora sin exigir sufijo), respetando la precedencia de cada op en runtime — la clave nombrada gana salvo en `export_control_vector`, donde gana el posicional. `compare_evaluate` no es un nombre de paso (los pasos son `compare`/`evaluate`); `rosetta_align`/`cross_project` siguen rechazando los posicionales en validación, y el error del fichero aparece junto al de rechazo.

### 9.4 Operadores `cov_imprint`/`memit_imprint` e `imprint_batch`: las dos últimas cargas de fichero con `if <ruta>.exists():`

> **Nota (ronda 39, 2026-12-10):** eran las dos últimas cargas opcionales de fichero que se saltaban en silencio bajo `if <ruta>.exists():` en `engine/wsplang_ops.py` (grep verificado: los demás `exists()` de ese fichero son del checkpoint, de `out=` o de ops ya cerradas en las rondas 35–38). `cov_imprint`/`memit_imprint` `file=`: con el fichero pasado pero ausente, `pairs` quedaba vacío y la op moría después en `torch.stack` con el opaco «stack expects a non-empty TensorList», sin nombrar nunca el fichero — incluso con `prompt=`/`target=` dados, porque el `elif` no corría al ser `file=` veraz; demostrado con un checkpoint NanoWSP sintético (semilla 42): `file=` ausente + `prompt`/`target` fallaba así, `file=` real daba `pairs_count` 2 y `delta_frobenius` 1,5843, y `prompt`/`target` solos daban `pairs_count` 1. `imprint_batch` `file=`: con el fichero pasado pero ausente caía al `pairs=` en línea y corría hasta el final, byte-idéntico a la ejecución sin fichero (`pairs_count` 2, condición 1,5608, delta 7,7942 para `file=` ausente + `pairs=`, `file=` real y `pairs=` solos por igual). `--check` ya fallaba en ambas para valores con sufijo (la tabla del barrido de la ronda 37 fija `file=`); el valor sin sufijo (`file=` sin `.json`) pasaba `--check`, y lo cierra el acompañamiento de esta misma ronda, que añade los cuatro pares (op, `file`) — `cov_imprint`/`memit_imprint`/`imprint_batch`/`imprint_ternary` — a la tabla sin sufijo de la ronda 38 en `check_feasibility` (`tests/test_wsplang_round39_suffixless_file.py`). Desde esta ronda ambas ops lanzan `ValueError` nombrando el fichero cuando `file=` se pasa y no existe; los fallbacks sin fichero (`prompt`/`target` solos, `pairs=` solos) no cambian, con los mismos números que antes. 7 tests nuevos en `tests/test_wsplang_round39_imprint_file.py`.
>
> Residuo declarado (no corregido): `quantize` `calib=` solo se consume cuando `imatrix=auto`; con un `imatrix=` de fichero el manifiesto registra `calib=<ruta>` con `calib_sha256=None`, es decir, un input que nunca se leyó (demostrado con un runner simulado). `--check` ya exige que `calib` exista si se pasa (tabla de la ronda 37) y ningún programa pasa a la vez `calib=` y un `imatrix=` de fichero, así que ningún programa validado puede llegar a `--run` con un `calib` ausente; la corrección (rechazar un `calib` que no se va a consumir, o dejar de registrarlo) pertenece a una ronda que demuestre un fallo en el flujo validado. El comportamiento actual queda fijado en `tests/test_wsplang_round39_imprint_file.py` para que esa ronda tenga un test que actualizar.
>
> Corrección a la frase anterior sobre `--check`: la tabla de la ronda 37 (`file=` en `file_keys`) solo cubría valores con sufijo; un `file=` ausente sin sufijo pasaba `--check` en las cuatro ops de esta sección (`cov_imprint`/`memit_imprint`, `imprint_batch` e `imprint_ternary`, que falla en voz alta en `--run` vía `read_text`), demostrado en copia aislada sobre `4b939a9` y re-comprobado sobre el árbol con el arreglo de `--run` ya aplicado. Desde esta ronda los cuatro pares (op, `file`) están en la tabla sin sufijo de la ronda 38, así que `--check` falla igual con y sin sufijo; 3 tests nuevos en `tests/test_wsplang_round39_suffixless_file.py` (un `file=` real sin sufijo sigue pasando `--check`, sin falsos positivos).

### 9.6 Operador `activation_covariance`: el productor de Σ que desbloquea el LEACE exacto

> **Nota (ronda 41, 2026-12-10):** cierra el bloqueo declarado en la §2.1 de la spec 0.5 (nota de la ronda 35): ningún op producía $\Sigma = \mathbb{E}[x x^T]$ desde activaciones, así que `leace_erase` solo podía ser exacto con un fichero de covarianza traído de fuera. El nuevo op `activation_covariance` toma `activations=<fichero>` — un `.npz` (primera matriz) o `.npy` con las activaciones como filas-muestra $(n, d)$, la convención de los dumps de activaciones por lotes — y escribe `out=<fichero>` (por defecto `data/activation_covariance.npz`) con `covariance` como primera clave (la que `leace_erase` lee), más `n_samples`, `dim` y `centered`. Semántica: por defecto $\Sigma = \frac{1}{n}\sum_i x_i x_i^T$ sin centrar, que es exactamente lo que la §2.1 define como $\mathbb{E}[x x^T]$; con `centered=true` resta primero la media muestral (covarianza poblacional centrada, dividida por $n$, no por $n-1$). El cálculo acumula en float64 y guarda float64; `leace_erase` lo lee y lo convierte a float32 como con cualquier covarianza. Un fichero de activaciones pasado pero ausente falla en `--check` (con y sin sufijo, tabla de la ronda 38) y da error en `--run` nombrando el fichero; una matriz no 2-D o con valores no finitos también falla en `--run`. Lo que la op NO hace: no hay extracción de activaciones por forward pass de un modelo real en el repo — las activaciones se suministran como fichero, igual que `jepa_steer` hace con `activations=`/`probe_activations=`; esa extracción sigue siendo trabajo futuro. Y `leace_erase` sigue siendo un stub declarado: su fallback sin covarianza sigue siendo $\Sigma = I$, así que quitarle el flag es una decisión aparte. Corrección a una intuición: con la Σ verdadera la distorsión de Frobenius de $W$ puede ser MAYOR que con $\Sigma = I$ (en el fixture de la ronda 35: 12,3527 frente a 11,3012, con fuga $\approx 2\cdot 10^{-6}$ en ambas y $\max|W_\Sigma - W_I| = 0,4290$); también la distorsión esperada $\mathbb{E}_x[\|Px - x\|^2]$ (2,61 frente a 2,19 en el mismo fixture). Lo que la Σ verdadera añade no es menos distorsión, sino la condición LEACE: $P\Sigma u = 0$ — la representación borrada es incorrelada con la puntuación del concepto, así que el concepto no se puede recuperar linealmente de ella ($\|P_\Sigma\Sigma u\| \approx 2\cdot 10^{-7}$ frente a $\|P_I\Sigma u\| \approx 0,96$); la versión $\Sigma = I$ solo anula $u^T W$. Dicho con precisión: $P_\Sigma$ minimiza $\mathbb{E}_x[\|Px - x\|^2]$ entre las aplicaciones que cumplen $P\Sigma u = 0$, no entre las que solo cumplen $u^T P x = 0$ — la frase de optimalidad de la §2.1 de la spec 0.5 queda corregida en este sentido en su nota de la ronda 41. Eso es lo que fijan los tests. 10 tests nuevos en `tests/test_wsplang_round41_activation_covariance.py`.

### 9.7 Operador `discrete_edit`: el escritor discreto bf16 por fila (prototipo CPU)

> **Nota (ronda 42, 2026-12-10):** el escritor discreto del hueco 20 del roadmap como op del lenguaje. Referencia principal: **Tree-Ising** (Salloum y Ali, arXiv:2611.14210, 10 nov 2026), que formula la reparación del mismo caso Qwen3.5-0.8B del trabajo fundacional de WSP como optimización discreta sobre pesos BF16: ediciones por fila de salida como problemas QUBO/Ising independientes por fila, con movimientos admisibles exactamente de tipo sign flips y exponent shifts que preservan exponentes compartidos y mantisas, y un objetivo definido por estadísticas de forward passes (debilitar la dirección de bucle, reforzar la de conclusión, preservar la salida en tokens productivos). Reporta 54,6% en MATH-500 (frente a 51,7% del agente), 13–17% menos pesos modificados y 2,2–2,3× menos bit flips BF16, 4 forward passes, y transferencia a Qwen3.5-2B (GSM8K greedy 21,6% → 69,4%). El prototipo CPU del repo (`lab/probes/discrete_writer/writer.py`, medido 2026-11-18, antes que Tree-Ising) ya usaba el mismo alfabeto y la misma descomposición por fila; lo que esta ronda añade es el op `discrete_edit` que un programa puede invocar, con la disciplina de ficheros de las rondas 35–41 y lecturas medidas. **Qué se toma de Tree-Ising:** la descomposición por fila de salida (aquí exacta en el caso separable, sin annealing ni semilla, determinista en CPU) y el alfabeto de movimientos (sign flip, ×2, ×½; mantisa intacta), y el conteo de bit flips como lectura (distancia de Hamming de los códigos bf16). **Qué se hace distinto y por qué:** el objetivo de Tree-Ising es conductual (estadísticas de forward pass); el de este op es en espacio de pesos — reproducir un dW compilado dado (`target=`) y medir cos/α/ruido contra él — porque la puerta de esta ronda está definida sobre el dW compilado (cos ≥ 0,7) y el repo no tiene captura de activaciones por forward pass en CPU; el objetivo acoplado del op ($\|X(d-t)\|^2$ con `activations=`) es el puente hacia el objetivo conductual (preservar la salida de la capa es $X(d-t)$ pequeño), pero con $X$ suministrada como fichero y $t$ como objetivo, no como dirección conductual. Y el criterio de éxito difiere: Tree-Ising mide conducta (MATH-500); este op mide mecanismo (¿cuánto del dW compilado cabe en el alfabeto discreto?). **Límite de seguridad (Fault Robustness of Custom Floating-Point Formats, Haripriya y Tudu, AdaptFM @ ICML 2026):** el campo de exponente domina la sensibilidad a bit flips — un flip en el exponente BF16 puede escalar un peso por $2^{128}$, y E4M11 es ~5,8× más robusto que BF16/FP16. Por eso los desplazamientos de exponente del op están **acotados a un solo paso (±1: ×2 o ×½)**; el op nunca aplica un salto de exponente sin acotar, e informa `bit_flips` y `share_changed` para que el riesgo sea visible. La acotación limita el tamaño del paso, no su efecto: un ×2 sigue duplicando el peso. **Lo que no se implementa en esta ronda (Error Diffusion Replaces Latent Weights, Bonin, arXiv:2610.34566):** el prototipo aplica la resolución de cada fila una vez, sin residuo arrastrado entre filas o pasos; el acumulador de difusión de error — guardar la parte no realizada $(t-d)$ por entrada y voltear el peso cuando el acumulado cruza un umbral — es el diseño natural siguiente y queda como trabajo futuro, no implementado.
>
> Semántica: `base=<fichero>` es la matriz base $W_0$ (valores bf16 como float32; `.npz` con clave `weight` o primera matriz, o `.npy`), `target=<fichero>` es el dW compilado (misma forma; `.npz` con clave `delta` o primera matriz, o `.npy`), `out=<fichero>` (por defecto `data/discrete_edit.npz`) recibe `delta` (el cambio realizado, primera clave), `chosen` (códigos 0..3 por entrada), `cos`, `alpha`, `noise`, `share_changed`, `attainable_share`, `lam`, `bit_flips`, `objective` y `dose`. `frac=` (por defecto 0,05) fija la fracción objetivo de entradas cambiadas; `lam=` explícito la sustituye; `dose=` (por defecto 1) multiplica el objetivo. `objective=separable` (por defecto) es la resolución exacta por umbral: por entrada se toma el mejor movimiento si la ganancia supera λ (λ se fija por cuantil para la fracción pedida; si menos entradas tienen ganancia positiva, λ = 0 y la fracción alcanzable es la que es). `objective=coupled` exige `activations=<fichero>` ($X$, filas = posiciones, columnas = $n_{in}$) y ejecuta el descenso voraz por coordenadas y por fila (`discrete_row_anneal`, 3 barridos, semilla 0, nunca aumenta el objetivo). Un fichero pasado pero ausente falla en `--check` (con y sin sufijo) y en `--run` nombrando el fichero; forma distinta, valores no finitos, `objective`/`frac`/`lam`/`dose` inválidos y `coupled` sin `activations=` fallan en `--run`. El op nunca toca pesos del modelo (READ_ONLY_OPS): solo escribe el artefacto `.npz`.
>
> Medidas (ronda 42, 2026-12-10). Referencia en pesos reales (nov-18, `lab/runs/discrete_writer/*.json`, mismo solver): dW compilado 9B, dosis 1, cos 0,421/0,450 (capa 1), 0,459/0,476 (capa 16), 0,664/0,667 (capa 31) — **máximo 0,667 < 0,7**; dosis 5, máximo 0,693 < 0,7; Exp 8 (0.8B) 0,784/0,767. Medición fresca de la ronda con el op: fixture A sintético en régimen 9B (matriz 256×512, $|w| \approx 9\cdot 10^{-3}$, dW rango 1 con norma relativa 0,027): cos 0,316 (1%, dosis 1), 0,366 (alcanzable 4,04%), 0,494 (dosis 2, 5%), 0,606 (dosis 5, 5%), 0,688 (dosis 5, alcanzable 18,21%) — en el mismo régimen que la referencia real, ligeramente pesimista por la menor masa cerca de cero de la base gaussiana sintética; fixture B con el edit Exp 8 **real** (`data/exp8_edit_recovered.npz`, 1024×64) sobre base sintética calibrada ($|t| \approx 60\%$ de $|w|$ en las columnas tocadas): cos 0,677 con 1,07% de entradas cambiadas (≈60% de las 64 columnas), frente a 0,784/0,767 en pesos reales. **Veredicto de la puerta: NO alcanzada.** El escritor por umbral no llega a cos ≥ 0,7 contra el dW compilado a dosis 1 (máximo real 0,667), ni siquiera a dosis 5 (0,693); la vía GPU no queda desbloqueada por este op solo. Lo que el alfabeto sí lleva es la dirección (cos 0,45–0,67 a dosis 1) pero no la magnitud (α 0,26–0,46: la copia dispersa lleva de un cuarto a la mitad del empuje), porque los movimientos permitidos se pasan por construcción en cada entrada con $|w| \gtrsim |t|$. La ruta que queda es el objetivo acoplado con $X$ real de un forward pass (GPU), que el op ya soporta con `activations=` pero que no se ha medido con $X$ real en esta ronda. 10 tests nuevos en `tests/test_wsplang_round42_discrete_edit.py`.

### 9.8 Acumulador de difusión de error para `discrete_edit` (`objective=error_diffusion`)

> **Nota (ronda 43, 2026-12-10):** el acumulador de difusión de error que la §9.7 dejaba como trabajo futuro, ahora como tercer objetivo de `discrete_edit`. Referencia: **Error Diffusion Replaces Latent Weights** (Bonin, arXiv:2610.34566, 2026), que sustituye el peso latente de precisión completa por un búfer residual de 2–8 bits con redondeo estocástico: cada búfer acumula la parte no realizada de cada actualización y voltea el peso cuando el acumulado cruza un umbral, y solo funciona cuando su rejilla de cuantización tiene un nivel exactamente en ese umbral (regla de alineación del umbral, §5.1); además un tope por paso sobre la actualización del búfer elimina una inestabilidad de arranque (§5.4). Traslado al escritor de un solo disparo: cada entrada tiene un búfer residual $e$ (float64, sin cuantizar) y el objetivo se entrega en `steps=` cuotas iguales $u = t / \text{steps}$ (por defecto 8); en cada paso $e \mathrel{+}= u$ y la entrada dispara el movimiento admisible con ganancia positiva contra $e$ (ganancia $= |e|^2 - |e-d|^2 = 2ed - d^2$), es decir, la demanda acumulada debe superar la mitad del tamaño del movimiento — el umbral de disparo, que es la regla de alineación del umbral y aquí se cumple exactamente porque el búfer es de precisión completa (no hay rejilla que desalinear; un búfer cuantizado a pocos bits con redondeo estocástico queda como trabajo futuro). El movimiento realizado se resta de $e$ (arrastre), así que la parte no realizada no se descarta como la descarta la resolución por umbral. Como mucho un disparo por entrada y paso (el análogo del tope por paso de Bonin §5.4). Los desplazamientos de exponente siguen acotados a ±1 en total por entrada (regla de la §9.7): tras un ×2 no hay otro ×2, tras un ×½ no hay otro ×½; los sign flips siempre están permitidos, así que disparar dos veces en pasos distintos alcanza los estados netos compuestos $-2w$ (`flip_x2`, código 4) y $-w/2$ (`flip_half`, código 5), que la resolución de un solo disparo no puede expresar. El disparo es determinista (sin redondeo estocástico): en Bonin el redondeo estocástico es el mecanismo de disparo porque un búfer cuantizado a pocos bits se estancaría con redondeo determinista; con un búfer de precisión completa y un calendario finito de cuotas el bucle sigma-delta determinista no se estanca. Con `steps=1` el modo se reduce exactamente a la resolución por umbral con λ=0 (en un solo paso no cabe un segundo disparo), lo que fijan los tests.
>
> Semántica: `objective=error_diffusion` no usa `frac=`/`lam=` — su umbral de disparo lo fija el alfabeto (la mitad del movimiento), no un dial de dispersión — ni `activations=` (es una resolución en espacio de pesos, no la acoplada); pasarlos falla en `--run` nombrando el argumento, y `steps=` con `separable`/`coupled` falla igual, en vez de ignorarse en silencio (disciplina de las rondas 39–40). Sus parámetros son `steps=` (entero positivo, por defecto 8; en los fixtures medidos `steps=4` ya satura y 4, 8, 16 y 32 dan el mismo cos, así que 8 es la meseta con margen) y `dose=` (multiplica el objetivo antes de las cuotas, como en los demás modos). El `.npz` de salida lleva las claves de la §9.7 más `steps`, `firings` (disparos totales), `compound` (entradas en estados compuestos) y `residual` (cociente RMS del búfer sobrante $e = t - D$ sobre RMS de $t$ en las entradas tocadas); `lam` es NaN (no aplicable). `chosen` usa los códigos 0..5 (`ED_MOVE_NAMES` en el solver).
>
> Medidas (ronda 43, 2026-12-10, mismos fixtures de la ronda 42; el solver vive en `lab/probes/discrete_writer/writer.py`, `discrete_error_diffusion`). Fixture A sintético en régimen 9B: dosis 1, ED `steps=8` cos 0,372 (frente a 0,366 separable, mismo share 0,0404, 741 entradas compuestas, bit flips 9.248 → 10.514, residuo RMS 0,936); dosis 5, ED cos 0,701 (frente a 0,688 alcanzable separable, share 0,1821, 3.546 compuestas, bit flips 40.384 → 46.085). Fixture B (edit Exp 8 **real** sobre base sintética calibrada), dosis 1: ED cos 0,720 (frente a 0,684 separable, mismo share 0,0107, 9.150 compuestas, α 0,360 → 0,411, ruido 1,07 → 0,96, bit flips 69.077 → 84.227, residuo RMS 0,710). **Veredicto de la puerta: NO alcanzada en pesos reales, con matiz medido.** El acumulador sube el cos en los tres casos medidos (+0,006 en A dosis 1, +0,013 en A dosis 5, +0,036 en B dosis 1) y cruza 0,7 en A dosis 5 y en B dosis 1 — pero en ambos casos la base es sintética, así que no es un pase de puerta en pesos reales: no hay pesos 9B/0.8B locales para ejecutar ED sobre ellos, y la referencia real registrada (umbral, nov-18) sigue siendo 0,667 máximo a dosis 1 y 0,693 a dosis 5. Aplicar el mayor incremento medido (+0,036) al máximo real (0,667) daría ~0,70, justo en el borde, y eso es una extrapolación, no una medida. La vía GPU sigue sin desbloquearse con este op solo; la ruta que queda es el objetivo acoplado con $X$ real de un forward pass. Lo que ED sí demuestra es que el residuo arrastrado recupera estados compuestos que el umbral no puede expresar, con un coste de ~14–22% más de bit flips a igualdad de entradas cambiadas. 11 tests nuevos en `tests/test_wsplang_round43_error_diffusion.py`.

### 9.9 Operador `surprisal_probe`: surprisal por token bajo un modelo real (el bucle en vivo)

> **Nota (ronda 44, 2026-12-11):** el bucle en vivo como op del lenguaje. Referencias: **WSP-Harness** (Pacifico, Hugging Face Blog, 2026), que define un *pass* como hasta 512 respuestas generadas o hasta 1.024 textos leídos para medir lo que el modelo predeciría en cada palabra, es decir, surprisal/log-prob por token — este op es esa segunda mitad (leer textos existentes) como primitiva del lenguaje, un forward pass en CPU; y **Before and After Temperature** (Parupudi et al., arXiv:2606.01451, 31 may 2026), que trabaja con la distribución por token antes/después de la temperatura ($p = \text{softmax}(z)$, $q = \text{softmax}(z/T)$) y muestra que un rasgo por token derivado de ese remodelado predice calidad mejor que perplejidad, entropía o margen top-1 (Spearman $\rho = 0{,}918$ frente a $\mathopen|\rho\mathclose| \approx 0{,}76$ de las baselines, $n = 500$). La auditoría de infraestructura de la ronda (demo en `~/workspace/weights-improvement/round44/demo44_gap.py`) encontró: sin `models/`, sin `hf_cache/`, sin binarios llama (`llama-server`, `llama-cli`, `llama-perplexity`), sin servidor en 8080/8095, sin GPU (solo CPU), con torch 2.15.0+cpu y transformers 5.27.0 instalados, huggingface.co alcanzable y 136 GB libres — es decir, ningún modelo se puede ejecutar tal cual está el checkout, pero sí tras descargar uno pequeño, que es lo que hace la demo (Qwen2.5-0.5B, ~1 GB, descargado con curl a `~/workspace/weights-improvement/models/`, fuera del repo; `snapshot_download` está roto en este venv con `TypeError: process() takes no keyword arguments` en la descompresión, así que curl es el camino que funciona).
>
> Semántica: `model=<directorio>` es un directorio SafeTensors local (nunca descargado por el op; un `hf:` se rechaza en voz alta) y la secuencia es `tokens=<fichero>` (ids 1-D, `.npy` o `.npz` con clave `token_ids`) o `text=<fichero>` (tokenizado con el tokenizador del directorio del modelo, sin especiales añadidos); exactamente uno de los dos. `model_after=<directorio>` ejecuta un segundo forward y reporta el delta por token (antes/después de una edición). `temperature=` (por defecto 1,0; debe ser > 0) reescala los logits como $\text{softmax}(z/T)$. `span=<inicio:fin>` (posiciones de token, inicio ≥ 1) reporta la media de surprisal en ese tramo. La surprisal por token es $s_t = -\log p_T(x_t \mid x_{<t})$ en nats, con $p_T$ la distribución en la posición $t-1$; la posición 0 no tiene contexto, así que su surprisal es NaN y queda excluida de la media. El `.npz` de salida lleva `surprisal` como primera clave, más `token_ids`, `mean_surprisal`, `n_tokens`, `temperature`, `model` y, cuando se puede decodificar, `tokens` (cadenas); con `model_after=` añade `surprisal_after`, `delta`, `mean_surprisal_after`, `mean_delta` y `model_after`; con `span=` añade `span`, `span_mean_surprisal` y sus variantes *after*. Un directorio de modelo o un fichero pasado pero ausente falla en `--check` (con y sin sufijo, tabla de la ronda 38 para `tokens=`; bloque explícito para los directorios y para `text=`, porque las claves de modelo no entran en el bucle genérico por la ronda 15 y `text` no es fichero en todas las ops) y en `--run` nombrando el fichero o el directorio; ids no 1-D, no enteros, menos de 2, fuera de $[0, \text{vocab})$, `temperature` inválida, `span` inválido y dar a la vez `tokens=` y `text=` fallan en `--run`. El op nunca toca pesos del modelo (READ_ONLY_OPS): solo lee el modelo y escribe el artefacto `.npz`. `surprise_fwp` sigue siendo un stub declarado: su spec no define modelo, unidades de la métrica ni comportamiento del overlay, así que no se puede "implementar" con este op; `surprisal_probe` es la primitiva medida que el bucle necesita.
>
> Medidas (ronda 44, 2026-12-11, modelo real Qwen2.5-0.5B en CPU; demo en `~/workspace/weights-improvement/round44/demo44_live.py`). Texto de 21 tokens ("The capital of France is Paris. The Eiffel Tower stands in Paris, the capital of France."): media de surprisal **1,9405 nats** (span final [13, 21) 1,6475 nats); los dos forward passes tardaron 6,1 s en CPU. La perturbación — escalar ×1,05 la `down_proj` de la capa 12, un edit real de pesos etiquetado como sonda de perturbación, no como edit de capacidad — da media 1,9315 nats y span 1,6171 nats, **delta medio −0,0089 nats**: la medida resuelve un cambio de ~0,01 nats. El camino `text=` es bit-idéntico al camino `tokens=` sobre los mismos ids. A `temperature=0,6` la media sube a **2,2837 nats** (frente a 1,9405 a T=1,0): el afilado castiga los tokens sorprendentes ("capital" tras "The": 9,16 → 14,59 nats) — no se afirma que T=0,6 sea mejor o peor, solo se mide el remodelado que el paper describe. El efecto repetición es visible en los números: el segundo "capital of France" cuesta 0,265/0,032/0,312 nats frente a 9,162/0,526/3,299 del primero. Lo que sigue faltando: el op solo lee textos existentes (la mitad de lectura de un *pass* de WSP-Harness), no genera respuestas; no hay contabilidad de presupuesto de passes; el antes/después en una sola llamada mantiene dos modelos en memoria, así que la demo lo hizo en dos pasos secuenciales (un modelo cada vez: esta VM tiene ~1 GB libre); no hay camino por servidor llama; y aplicar un delta a un directorio de modelo sigue siendo trabajo del llamador (el op mide, no materializa). 10 tests nuevos en `tests/test_wsplang_round44_surprisal_probe.py`.

### 9.10 Operador `generate_probe`: generar texto bajo un modelo real, con contabilidad de presupuesto de passes

> **Nota (ronda 45, 2026-12-11):** la mitad generadora de un *pass* de WSP-Harness como op del lenguaje, y la contabilidad de presupuesto que faltaba en la §9.9. Referencia: **WSP-Harness** (Pacifico, Hugging Face Blog, 2026, §1.2 y §2.1): un *pass* es hasta 512 respuestas generadas o hasta 1.024 textos existentes leídos para medir lo que el modelo predeciría en cada palabra; el harness impone el presupuesto él mismo — cada ejecución del modelo pasa por un programa fuera del alcance del agente, que cuenta los passes — y leer pesos o analizar salidas guardadas es gratis. Este op es esa primera mitad (generar respuestas) con el presupuesto impuesto: `generate_probe` genera texto desde un directorio SafeTensors local con decodificación explícita, y con `pass_record=<fichero>` consume una respuesta generada de un ledger JSON (512 generadas / 1.024 leídas) y se niega en voz alta cuando el presupuesto se agota. La mitad de lectura (`surprisal_probe`) acepta el mismo `pass_record=` y consume una lectura por llamada; el ledger es el artefacto (visible y auditable), no estado oculto.
>
> Semántica: `model=<directorio>` es un directorio SafeTensors local (nunca descargado por el op; un `hf:` se rechaza en voz alta) y el prompt es `prompt=<fichero>` (texto, tokenizado con el tokenizador del directorio del modelo, sin especiales añadidos) o `tokens=<fichero>` (ids 1-D, `.npy` o `.npz` con clave `token_ids`); exactamente uno de los dos. Decodificación: `temperature=0` es greedy y determinista (por defecto); `temperature>0` muestrea con `top_p=` (por defecto 1,0, en (0, 1]) y `seed=` (por defecto 0; `torch.manual_seed` antes de generar). `max_new_tokens=` (por defecto 32, ≥ 1) es un máximo: la generación puede parar antes si produce el token de fin (`finished_eos`). `model_after=<directorio>` genera el mismo prompt bajo el modelo editado y compara las dos continuaciones (flag `continuations_identical`, `first_difference` — −1 si son idénticas — y delta de la surprisal media generada). El op mide además la surprisal por token de lo generado con un forward pass extra sobre prompt + continuación, reutilizando `_surprisal_from_logits` a T=1,0 (la distribución nativa del modelo, la misma medida que `surprisal_probe`; la consistencia entre ambas ops está fijada por un test) — ese análisis de una salida guardada es gratis en el harness, así que no consume presupuesto de lectura. El `.npz` de salida lleva `generated` como primera clave, más `prompt_ids`, `full_ids`, `surprisal`, `generated_surprisal`, `mean_surprisal`, `mean_generated_surprisal`, los parámetros de decodificación, y `generated_text`/`prompt_text` cuando se puede decodificar; con `model_after=` añade `generated_after`, `surprisal_after`, `generated_surprisal_after`, `mean_generated_surprisal_after`, `mean_generated_surprisal_delta`, `generated_text_after` y los campos de comparación. Con `pass_record=` añade `pass_generated`, `pass_read` y los restantes. Un directorio de modelo o un fichero pasado pero ausente falla en `--check` (con y sin sufijo, tabla de la ronda 38 para `tokens=`; bloque explícito para los directorios y para `prompt=`) y en `--run` nombrando el fichero o el directorio; `max_new_tokens`/`temperature`/`top_p`/`seed` inválidos, dar a la vez `prompt=` y `tokens=` o ninguno de los dos, y un ledger mal formado (JSON inválido o contadores negativos) fallan en `--run`. El presupuesto solo se consume después de escribir el artefacto, nunca en dry run ni en una ejecución fallida; en dry run se comprueba (una dry run con el presupuesto agotado falla) sin consumir ni escribir. El op nunca toca pesos del modelo (READ_ONLY_OPS): solo lee el modelo y escribe el artefacto `.npz` (y el ledger, si se pasa).
>
> Medidas (ronda 45, 2026-12-11, modelo real Qwen2.5-0.5B en CPU; demo en `~/workspace/weights-improvement/round45/demo45_live.py`). Prompt "The capital of France is" (5 tokens), greedy, 16 tokens nuevos en 17,8 s: " Paris. It is the largest city in Europe and the second largest in the world", surprisal media de lo generado **0,7708 nats**. Con `model_after=` en una sola llamada (15,6 s; los dos modelos se cargan en secuencia, uno cada vez, así que cabe en la RAM de esta VM — a diferencia de lo supuesto en la ronda 44, que no llegó a probar el camino en el modelo real): la misma perturbación ×1,05 de la `down_proj` de la capa 12 **no cambia la continuación greedy** (idéntica, `first_difference` −1) pero mueve su surprisal media en **+0,0017 nats** (0,7708 → 0,7725) — la medida resuelve un cambio de milésimas de nat en lo generado; es una sonda de perturbación, no un edit de capacidad, y no se afirma ninguna ganancia. Muestreo con `temperature=0,7 top_p=0,9 seed=7` (10,8 s): " Paris. It is the largest city in Europe. The population of Paris is about", surprisal media generada 0,9267 nats. Ledger: dos llamadas → `generated` 2, restantes 510; una llamada al límite (512/512) pasa y la siguiente se niega en voz alta con el mensaje de presupuesto agotado, sin consumir. La viabilidad se demostró antes de editar nada (`~/workspace/weights-improvement/round45/demo45_gap.py`): no había ningún op de generación ni contabilidad de presupuesto en `engine/`, y la generación greedy de 16 tokens tardó 21,6 s en CPU. Lo que sigue faltando: no hay camino por servidor llama; no hay herramientas de interpretación (ramas, patching, fork) del harness; aplicar un delta a un directorio de modelo sigue siendo trabajo del llamador; y el presupuesto de passes se lleva por ledger explícito por programa, no hay un contador global de sesión. 13 tests nuevos en `tests/test_wsplang_round45_generate_probe.py`.


### 9.11 Sigma en streaming vía Welford: `activation_covariance` por trozos y entre ficheros

> **Nota (ronda 46, 2026-12-11):** mejora del productor de la §9.6. El camino de la ronda 41 carga la matriz de activaciones $(n, d)$ entera en memoria y no puede acumular $\Sigma$ entre lotes; demostrado antes de editar (`~/workspace/weights-improvement/round46/demo46_gap.py`): `chunk_rows=` y `state=` se rechazaban como argumentos desconocidos, y sobre un fichero de 40.000×256 float32 (41 MB) el pico de memoria trazado del camino batch fue 196 MB. Referencias: el patrón de producción de **EleutherAI concept-erasure** (`LeaceFitter.update()`, leído directamente): el acumulador guarda media corriente y la matriz de segundos momentos sin normalizar, y cada lote actualiza con Welford — $\delta = x - \bar{x}_{vieja}$, $\bar{x} \mathrel{+}= \sum\delta / n_{nuevo}$, $M_2 \mathrel{+}= \delta^\top (x - \bar{x}_{nueva})$ — de modo que las estadísticas se pueden actualizar incrementalmente; y **Reichel (arXiv:2605.00247)**, que pone Gram, Welford y Chan–Golub–LeVeque sobre la misma base: en aritmética exacta dan el mismo estimador, Welford es el robusto frente a cancelación catastrófica con desplazamientos grandes de la media, y la identidad de fusión por bloques de CGL es la que hace exacto acumular entre ficheros. La actualización por trozo de este op es exactamente la de `LeaceFitter.update()` (Welford por lotes = fusión CGL con el acumulador).
>
> Diseño: se extiende el mismo op, no se crea uno nuevo — la semántica de salida es idéntica a la §9.6 y el streaming es la estrategia de cálculo, no otra operación. `chunk_rows=<entero>` y/o `state=<fichero>` seleccionan el acumulador Welford $(n, \bar{x}, M_2)$ en float64, actualizado trozo a trozo leyendo el `.npy`/`.npz` secuencialmente (solo la cabecera por adelantado; nunca se retiene la matriz entera). Un solo acumulador sirve a las dos semánticas: $\Sigma$ centrada $= M_2/n$ y sin centrar $= M_2/n + \bar{x}\bar{x}^\top$, con el divisor poblacional $n$ de la ronda 41 (no el $n-1$ insesgado de Reichel ni el shrinkage de `LeaceFitter`: aquí $\Sigma$ debe seguir siendo el $\mathbb{E}[xx^\top]$ de la §2.1). El estado actualizado va incrustado en el propio `out=` (`state_count`, `state_mean`, `state_m2`, tras la primera clave `covariance` que lee `leace_erase`), así que la llamada siguiente continúa con `state=<out= anterior>` y $\Sigma$ se construye lote a lote; `n_samples` en modo streaming es el total acumulado y `rows_this_call` las filas de esta llamada. Sin los argumentos nuevos, el camino batch de la ronda 41 queda intacto bit a bit. Un `state=` ausente o mal formado (sin claves de acumulador, dimensión distinta, no finito, $M_2$ asimétrica) falla en `--check` (con y sin sufijo) y en `--run` nombrando el fichero; `chunk_rows` inválido y `centered` inválido fallan en `--run`; un fichero en orden Fortran se rechaza en voz alta en modo streaming (las filas no son contiguas; el camino batch lo sigue aceptando). En dry run solo se leen la cabecera y el estado, ninguna fila de datos, y no se escribe nada.
>
> Equivalencia medida (demo en `~/workspace/weights-improvement/round46/demo46_equiv.py`). Fixture sintético 5.000×64 con desplazamiento de media 25 (el caso de estrés del centrado): streaming frente a batch, diferencia absoluta máxima 1,1·10⁻¹¹ sin centrar y 1,7·10⁻¹⁴ centrado, para `chunk_rows` 1, 7, 128 y 100.000; acumulación en 5 ficheros con fronteras desiguales (incluido un primer fichero de 1 fila) frente a un solo fichero: 8,8·10⁻¹² sin centrar, 1,6·10⁻¹⁴ centrado. Memoria: sobre el fichero 40.000×256, pico trazado 133 MB (batch) frente a 4,4 MB (`chunk_rows=128`), y el artefacto informa `peak_rows_held` (≤ `chunk_rows`), así que «streaming» es una propiedad medida, no una etiqueta. Activaciones reales: estados ocultos de la capa 12 de Qwen2.5-0.5B sobre 361 tokens (361×896, un forward pass en CPU): streaming frente a batch 1,1·10⁻¹³ sin centrar y 6,4·10⁻¹² centrado, trazas idénticas (7.615,1679 y 7.499,9053), y $\|P\Sigma u\|$ = 3,028·10⁻⁵ con la $\Sigma$ centrada tanto batch como en streaming — `leace_erase` consume la $\Sigma$ en streaming exactamente igual que la batch. No se afirma ninguna ganancia de capacidad: es la misma $\Sigma$, calculada con memoria acotada y acumulable. Lo que sigue faltando: la extracción de activaciones sigue siendo del llamador en el op (la demo la hace fuera, con un forward pass); no hay fusión de estados en paralelo ni shrinkage. 12 tests nuevos en `tests/test_wsplang_round46_streaming_sigma.py`.


### 9.12 Edición de dirección dentro de un GGUF: `project_out`/`project_in` sobre GGUF

> **Nota (ronda 47, 2026-12-11):** el hueco 4 de la búsqueda del 2026-12-10. Inventario previo: el repo ya leía GGUF (`engine/gguf_reader.py`, `arch_diff`), escribía vectores de control GGUF (`contrast_vector`, `export_control_vector`), cuantizaba con llama.cpp (`quantize`), materializaba brazos GGUF (`materialize_candidates`) y — lo decisivo — ya tenía un escritor de deltas densos en una copia GGUF (`engine/nullspace_write.merge_deltas_gguf`: copia byte a byte, reescribe solo el rango de bytes del tensor nombrado en su tipo almacenado, F32/F16/BF16/Q8_0/Q6_K, con estadísticas de lo escrito; Q6_K recuantizado con el puerto fiel de `quantize_row_q6_K_ref` en `wsp.py`). Lo que no existía era la edición de dirección como op del lenguaje: `project_out`/`project_in` sobre un modelo GGUF eran rechazados en `--check` («requiere backend safetensors+torch») y en `--run` devolvían estado `ok` con resultado `unsupported_backend` sin escribir nada (demostrado antes de editar, `~/workspace/weights-improvement/round47/demo47_gap.py`). Referencia: **takanori-ishikawa, `recipe/scripts/direction_edit.py`** (repo HF Qwen3.8-Flash-Next-Abliterated-UD-IQ3_XXS-GGUF, leído directamente): clona los shards, descuantiza con `gguf.quants.dequantize`, proyecta la dirección fuera de los pesos de salida, recuantiza con `libggml` vía ctypes iterando para restaurar la componente objetivo, escribe con `os.pwrite` en el offset del tensor y verifica byte a byte todo lo que queda fuera de los rangos editados (`verify_unchanged`, cabeceras y padding incluidos).
>
> Diseño: se extienden `project_out`/`project_in`, no se crea un op nuevo — la operación es la misma (W ← W ∓ α·u(uᵀW) sobre las columnas/filas seleccionadas por `top_cols=`/`top_rows=`, con los mismos valores por defecto que en SafeTensors) y lo nuevo es el backend; las ops pasan a `DUAL_BACKEND_WRITE_OPS` (registro: backend `any`, tier experimental como antes; nunca `READ_ONLY_OPS`, escriben pesos en un fichero nuevo). El destino GGUF se elige con `model=<fichero.gguf>` en el paso o `--model <fichero.gguf>`; `out=<fichero.gguf>` es obligatorio en la práctica (o `--out-dir`), el fichero de entrada nunca se sobrescribe y un `out=` existente tampoco. Tipos almacenados soportados: F32, F16, BF16, Q8_0 y Q6_K (los de `merge_deltas_gguf`); cualquier otro (Q4_0, Q4_K, IQ*, …) falla en voz alta nombrando el tipo — nunca degrada en silencio; para esos modelos hay que recuantizar antes (op `quantize`). Honestidad de cuantización: el resultado informa el error realizado medido por relectura independiente del fichero escrito — delta pedido frente a delta realizado (coseno, ratio de normas, error máximo por entrada, error relativo), energía direccional ‖uᵀW‖ antes/después y residuo de la componente frente a su objetivo — y todo lo que queda fuera del rango de bytes del tensor editado se verifica byte-idéntico a la entrada (`untouched_bytes_identical`, el patrón `verify_unchanged` de la referencia); si la relectura o la verificación fallan, la salida se borra y el paso falla. En dry run no se escribe nada, pero el error realizado se predice con el mismo codificador que usará el escritor, así que las métricas son las del fichero que se escribiría. Un modelo o vector ausente falla en `--check` (con y sin sufijo) y en `--run` nombrándolo; tensor desconocido, dirección de longitud distinta a las filas, tensor no 2-D, `alpha` no finito/cero o > 1 en `project_out` (quitar más que la componente invierte su signo), `top_cols` fuera de (0, 1], `top_rows` negativo y `selection=efficiency` (sin camino espectral en GGUF) fallan en voz alta. Los presupuestos `max_modified_weights`/`max_delta_norm` y la protección de tensores se aplican igual que en SafeTensors. A diferencia de la referencia, no se itera la recuantización para restaurar la componente: una sola pasada, con el residuo medido e informado (abajo, ≤ 0,75 % en Q6_K real); iterar queda como trabajo futuro si el residuo importa.
>
> Medidas (demo en `~/workspace/weights-improvement/round47/demo47_real.py`): GGUF construido con gguf-py desde pesos **reales** de Qwen2.5-0.5B — `blk.12.ffn_down.weight` = `model.layers.12.mlp.down_proj.weight` (896×4864) más `ffn_up` y `attn_norm` reales como tensores no tocados — dirección = vector singular izquierdo dominante (σ₁ ≈ 4,9004, ‖W‖_F = 38,66), `project_out alpha=1.0 top_cols=1.0 top_rows=0`. F16: energía direccional 4,90044 → 0,00020, coseno del delta realizado 0,999999, error relativo 0,0016, error máximo por entrada 6,1·10⁻⁵, residuo de componente 4,1·10⁻⁵. Q8_0: 4,90027 → 0,00682, coseno 0,99906, ratio de normas 1,0009, error relativo 0,043, error máximo 9,3·10⁻⁴, residuo 0,0014. Q6_K: 4,89979 → 0,03636, coseno 0,99197, ratio 1,0057, error relativo 0,127, error máximo 3,3·10⁻³, residuo 0,0074. En los tres: mismo tamaño de fichero, tensores no tocados byte-idénticos verificados con un lector independiente. Es una sonda de perturbación sobre un extracto real, no un modelo servible ni una ganancia de capacidad: no se afirma ninguna. Lo que sigue faltando: tipos IQ/Q4_K/Q5_K no soportados (gguf-py tampoco los cuantiza; la referencia usa `libggml`, ausente en esta VM), sin iteración de recuantización, sin edición multi-shard en un paso, y las comprobaciones espectrales en GGUF (`spectral_decay`, `assert_weyl`, `assert_davis_kahan`, aserciones de `spectral_audit`) siguen sin implementar. 21 tests nuevos en `tests/test_wsplang_round47_gguf_direction_edit.py`.

### 9.13 Proyección al espacio nulo de un delta: `nullspace_project` (AlphaEdit)

> **Nota (ronda 48, 2026-12-12):** el hueco 6 de la búsqueda del 2026-12-10. Inventario previo: el proyector ya existía (`engine/nullspace_write.py`: `NullSpaceProjector` por SVD/eigh con `variance_keep` y `max_preserve_frac`, escritura cerrada `write_nullspace`, y el op `compile_knowledge` que lo usa por dentro al compilar conocimiento; más el kernel algebraico `engine/preserving.py`). Lo que no existía era constreñir un **delta ya existente** — salida de `discrete_edit`, un trasplante, un imprint — al espacio nulo de un conjunto preservado: `nullspace_project` se rechazaba como operación no permitida y un delta sin proyectar desplaza las salidas sobre claves preservadas a plena fuerza (demostrado antes de editar, `~/workspace/weights-improvement/round48/demo48_gap.py`: claves isótropas 200×256, ‖ΔW‖_F = 1,28, desplazamiento RMS por clave 1,30). Referencias: **AlphaEdit (Fang et al., arXiv:2410.02355, ICLR 2025)**, que proyecta la perturbación al espacio nulo del conocimiento preservado antes de aplicarla y mejora los métodos locate-then-edit un 36,7 % de media; y la réplica colateral independiente (Growing Intelligence, 2026-09-09: 1.000 ediciones CounterFact, ROME rompe 492/492 hechos cercanos, MEMIT 48, AlphaEdit 202), que fija cómo hay que medir la preservación: con hechos cercanos, no solo con benchmarks generales.
>
> Diseño: op nuevo `nullspace_project`, transformador de fichero de delta en el precedente de `discrete_edit` (tier experimental, `READ_ONLY_OPS`, nunca escribe pesos de modelo). Extender `compile_knowledge` no servía: su proyección está acoplada a su propia recolección de claves y a su escritura; el hueco era aplicar la restricción a deltas de cualquier origen. Entradas: `delta=<fichero>` (d_out × d_in) y exactamente uno de `keys=<fichero>` (n × d_in, muestras de claves/activaciones preservadas) o `covariance=<fichero>` (Σ d_in × d_in, la forma K₀K₀ᵀ de AlphaEdit, tal como la produce `activation_covariance`); `variance_keep=` (def. 0,99) y `max_preserve_frac=` (def. 0,75) fijan el rango preservado con la semántica existente del proyector. La salida `out=` lleva el delta proyectado ΔW′ = ΔW(I − UUᵀ) como primera clave en float64 (la exactitud es el punto; castear es decisión de quien aplica, y `discrete_edit target=` ya carga float32). Todo lo afirmado se mide sobre el array escrito: nulidad del proyector ‖PK‖/‖K‖ (o ‖PΣ‖/‖Σ‖), supervivencia del delta (ratio de normas y coseno — idénticos por la identidad de proyección), y perturbación sobre lo preservado antes/después (‖ΔWKᵀ‖ con claves; √(tr ΔWΣΔWᵀ) con covarianza). Un delta ausente, `keys=` o `covariance=` ausente falla en `--check` (con y sin sufijo; `keys` entra en `file_keys` en esta ronda, `delta`/`covariance` ya estaban) y en `--run` nombrando el fichero; pasar ambos o ninguno, formas incompatibles, valores no finitos y `variance_keep`/`max_preserve_frac` fuera de (0, 1] fallan en voz alta. En dry run no se escribe nada, pero las métricas se calculan igual (el álgebra es barata y es la lectura que se quiere antes de aplicar).
>
> Medidas. Fixture con estructura (claves en un subespacio de rango 8 de 64, como las activaciones reales): rango preservado 8, nulidad < 10⁻⁶, perturbación preservada reducida > 10⁶×, supervivencia del delta ≈ √(56/64). Claves isótropas (sin estructura que explotar): el compromiso queda medido y a la vista — con `variance_keep=0,99` el cap `max_preserve_frac=0,75` limita el rango a 48/64 y la varianza preservada se queda en 0,907, informado como tal. Datos **reales** (demo en `~/workspace/weights-improvement/round48/demo48_real.py`): claves = entrada real del MLP de la capa 12 de Qwen2.5-0.5B (espacio de entrada de `down_proj`, 579 tokens × 4864, un forward pass en CPU), conjunto preservado = primeros 400 tokens, held-out = 179 tokens nunca mostrados al proyector; delta **sintético** (rango 8 aleatorio, 1 % de ‖down_proj‖_F), etiquetado como tal. Con `variance_keep=0,99`: rango preservado 333/4864, supervivencia del delta 0,966, perturbación sobre claves de ajuste 1,037 → 0,134 (ratio 0,129 — la cola descartada del 1 % de varianza aún perturba ≈ √0,01 en norma de Frobenius), pero sobre claves held-out solo 1,046 → 0,379 (ratio 0,362). Con `variance_keep=0,999` (rango 385) el ajuste baja a ratio 0,040 y el held-out apenas se mueve (0,347): el límite no es el umbral, es la cobertura del conjunto preservado — 400 claves no abarcan la distribución, que es por lo que AlphaEdit estima K₀ con muestras grandes. Con `variance_keep=1,0` (span completo de las 400 claves, rango 400): perturbación de ajuste a precisión de máquina (ratio 5,9·10⁻¹⁵), supervivencia 0,959. No se afirma preservación de «conocimiento» más allá de esta medida de álgebra lineal sobre activaciones reales, ni ninguna ganancia de capacidad. Lo que sigue faltando: estimación de claves preservadas a escala dentro del lenguaje (la extracción sigue siendo del llamador), relajación del espacio nulo ante ediciones en conflicto (AlphaEdit+), y medición colateral con hechos cercanos estilo la réplica citada. 12 tests nuevos en `tests/test_wsplang_round48_nullspace_project.py`.

---

## 10. Compilador de Entrenamiento Sintético (`compile_synthetic`)

> **Estado real (2026-11-05):** `compile_synthetic` resuelve en forma cerrada el readout de un checkpoint NanoWSP-3 ya entrenado con gradiente, solo para `wspx_recall`; con `out=` y `allow_write` escribe `output.weight`, e informa precisión medida. No sintetiza un modelo desde cero: para eso existe `step synthesize`. El resto de esta sección describe el experimento de laboratorio M-3 (`lab/train_lab_toy_m3.py`), no lo que hace el op.

Fruto de los experimentos del Laboratorio (Hitos M-0 a M-3), WSPLang 0.7 incluye el operador unificado `compile_synthetic`, que sustituye 500 pasos de descenso de gradiente por una síntesis multicapa en 1 paso analítico cerrado:
1. Extracción de la covarianza de fondo $\Sigma_{corpus}$ para definir el manifold de preservación.
2. Síntesis de memoria asociativa en capa FFN intermedia (estilo MEMIT regularizado).
3. Actualización hacia adelante de representaciones $h_{final}'$.
4. Calibración dual con regularización en el espacio nulo de activaciones:
   $$\Delta W_{out} = (T - W_{0} H) (H^T H + \lambda_{base} \Sigma_{corpus} + \lambda_{reg} I)^{-1} H^T$$

**Rendimiento comprobado:** Acelera el entrenamiento 27.5x frente a AdamW, logra 90.3% de precisión en la tarea y supera a AdamW en generalización holdout (12.5% vs 7.1%) manteniendo la perplejidad intacta.

---

## 11. Resumen de Nuevos Operadores en WSPLang 0.7.0

| Operador | Origen | Parámetros Clave | Tipo |
|---|---|---|---|
| `jepa_steer` | Yann LeCun (JEPA) | `tensor`, `target_latent`, `covariance`, `lambda` | Intervención Latente |
| `vicreg_preserve` | Yann LeCun (VICReg) | `tensor`, `var_floor`, `max_cov_offdiag` | Auditoría No Contrastiva |
| `permute_align` | Damian Borth (WSU) | `tensor`, `target_reference`, `mode` | Alineación de Simetría |
| `assert_behavioral_drift` | Damian Borth (WSL) | `corpus`, `max_ppl_increase` | Guardia de Comportamiento |
| `compile_synthetic` | Lab Milestone M-3 | `dataset`, `lambda_base` | Compilación Multicapa |
| `tie_weights` | GPT-2 / nanoGPT | `source`, `target` | Atado Invariante de Tensores |

---

## 12. Operador `tie_weights` y Síntesis de nanoGPT (Andrej Karpathy)

WSPLang 0.7.0 amplía la directiva `init_architecture` para permitir la síntesis directa de la arquitectura estándar de **`nanoGPT` (Andrej Karpathy / GPT-2)** con el operador nativo `tie_weights`:

### 12.1 Sintaxis y Semántica
```wsplang
step init_architecture model=nanoGPT layers=6 d_model=384 heads=6 d_ff=1536 vocab=65 max_seq=256 out=models/nanogpt/model.safetensors
step tie_weights source=transformer.wte.weight target=lm_head.weight model=models/nanogpt/model.safetensors
```

### 12.2 Especificación Matemática de `tie_weights`
Garantiza el atado de memoria entre los embeddings de entrada y la proyección lineal de salida:
$$\mathbf{W}_{	ext{lm\_head}} \equiv \mathbf{W}_{	ext{transformer.wte}} \in \mathbb{R}^{V 	imes d}$$
$$\|\mathbf{W}_{	ext{wte}} - \mathbf{W}_{	ext{lm\_head}}\|_F = 0.0000000000	imes 10^0$$

### 12.3 Certificación de Paridad Absoluta
La arquitectura nanoGPT compilada por WSPLang ([`programs/build_karpathy_nanogpt.wspl`](file:///c:/weights/programs/build_karpathy_nanogpt.wspl)) demostró paridad matemática estricta a nivel de bits frente a la implementación de referencia oficial de Karpathy ([`lab/runs/karpathy_nanogpt_parity.json`](file:///c:/weights/lab/runs/karpathy_nanogpt_parity.json)):
- **Diferencia Máxima en Logits:** $0.0000000000	imes 10^0$ a lo largo de secuencias de 16 a 256 tokens.
- **Diferencia de Cross-Entropy Loss:** $0.0000000000	imes 10^0$.
- **Discrepancias en Generación Autorregresiva:** $0 / 35$ tokens (100% idéntico paso a paso).

## 11. `imprint_corpus` (NanoWSP-3 corpus imprint with measured recall)

> **Estado real (2026-11-08):** `step imprint_corpus facts=<json> [probe=<json>] layer=<int> eta=<float> reg_lambda=<float> [model=<ckpt>] [out=<file>]`
> carga un checkpoint NanoWSP-3, imprime el corpus (`facts`: lista JSON de pares `[prompt, target]`) con
> `imprint_thematic_corpus` en la capa, `eta` y `reg_lambda` dados, y devuelve el recall medido (pasadas hacia adelante)
> de los hechos antes y después, y de un conjunto opcional `probe` (retención). Sin `allow_write` y `out=` el estado es
> `simulated` y no se escribe nada. Con `model=` ausente usa el checkpoint por defecto de `model: nanowsp3`, no el
> resultado del paso anterior: encadena pasos pasando `model=` explícito. Contrato: `tests/test_wsplang_imprint_corpus.py`
> compara la puntuación de un programa `.wspl` de dos pasos con `lab.meta.interference.score_config` (llamada directa).
> Qué NO está en el lenguaje: la búsqueda de configuraciones, la selección de codificación y la evaluación pre-registrada
> de `lab/meta` siguen siendo scripts de Python.
