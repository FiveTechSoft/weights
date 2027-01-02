# WSP Synthetic Learner 1.0, etapa 4 (2027-01-02)

**POSITIVO tras retorno y corrección, todo con MCP** (`validate_plan`
17/17 válido antes de medir; `validate_syntax` PASS sobre
`synthetic_learner_03.wspl`; ronda 187 intacta, nada encolado, sin
push). Símil: el niño ya no vive en una sola casa: vive tres casas
seguidas, con las mismas palabras significando cosas distintas en
cada una, y al volver a la primera sigue sabiéndola. Y cuando la
primera casa cambia su ley sin avisar, se da cuenta de la
contradicción, corrige solo esa habitación y guarda también la
versión antigua, por si acaso.

## Qué se añadió (etapa 4 de la estrategia)
Sin operaciones nuevas para el lenguaje; crecen los módulos del
organismo donde lo acumulativo lo exige: `synthetic_world.py`
(secuencia de tres mundos duros sucesivos sobre la misma superficie
de 64 símbolos, con diccionario, leyes, polisemia, homónimos y
excepciones distintos por mundo), `knowledge_memory.py` (recuerdo
por versión y registro de contradicciones con detalle de celdas
cambiadas), `rule_induction.py` (inductor reconstruido solo desde
el artefacto consolidado, y fusión de códigos-resultado equivalentes
descubierta de las experiencias), `hypothesis_engine.py` (conteo de
revisiones cuando la evidencia nueva cambia la hipótesis líder),
`synthetic_compile.py` (los símbolos no fiables cuentan en los
bytes) y `synthetic_eval.py` (batería acumulativa y controles).
Programa canónico `programs/synthetic_learner_03.wspl`; tests
`tests/test_synthetic_learner.py` 11/11 (5 de etapa 2 + 3 de etapa 3
+ 3 de etapa 4), ruff limpio con la configuración del repo.

Secuencia (dada por el diseñador, declarada): un organismo vive tres
mundos duros seguidos; tras aprender cada uno consolida su artefacto
(códigos por contexto más tablas) en una única memoria. Después de
los tres, cada mundo se remide en pares y composiciones sellados
reconstruido solo desde el artefacto recordado, no desde un objeto
vivo en RAM. Luego la contradicción: la ley del contexto 1 del
mundo 1 cambia en silencio, llegan experiencias de fase B solo de
pares ya vividos, el organismo se adapta y consolida la revisión
bajo el mismo mundo. La identidad de cada mundo se da como token,
como se daba el contexto en la etapa 3: descubrir fronteras de
mundo sin avisar no se afirma. Sin diccionario, sin regla, sin
donante, sin backpropagation.

## Resultado (20 semillas, puerta declarada antes)
Una negativa honesta y retorno y corrección, una cosa: v1, 19/20
semillas cruzaban y la semilla 1, mundo 3, sellaba 80,3 % en el
contexto 1 frente a la línea del 85 %, con pureza de códigos 100 %
y todos los fallos por abstención, ninguno por respuesta errónea.
Diagnóstico: un concepto partido en dos códigos (un alias restringido
con su propio código) partía el voto de resultados y marcaba
símbolos limpios como no fiables. Corrección: el inductor fusiona
códigos que co-ocurren como resultado en las mismas celdas en muchas
celdas (equivalencia genérica descubierta de las experiencias; los
homónimos nunca aparecen como resultado y no pueden fusionarse así).
V2, misma puerta:

| Medida | Resultado |
|---|---:|
| Sellado al aprender cada mundo (ctx0 / ctx1) | 98,3–100 % / 98,6–100 % |
| Composición sellada mundo 1 / 2 / 3 | 92,3–100 % / 98,4–100 % / 96,1–100 % |
| Retención tras los tres mundos, desde el artefacto | **100 % en los tres, 20/20 semillas** |
| Ablación memoria de un solo hueco (mundo 1) | 6,25 % (suelo sin aprendizaje) |
| Contradicción: caída ctx1 mundo 1 tras cambio silencioso | 4,4–11,9 % |
| Revisión: ctx1 recuperado / ctx0 retenido | 98,2–100 % / sin pérdida |
| Versión original recordada tras la revisión | 100 % de su composición inicial |
| Mundos 2 y 3 tras la revisión | idénticos a antes, 20/20 |
| Revisiones de hipótesis ctx1 / ctx0 | 342–502 / **0** |
| Controles mundo final: memorización / revuelto | 0 % / 0 % composición |
| Bytes: artefactos (3 mundos + 2 versiones) | 1.997–2.423 B frente a 157.988 B (≤1,53 %) |

- La memoria registra exactamente la contradicción del mundo 1 en
  las 20 semillas, con 261–356 celdas cambiadas entre versiones;
  guarda 2 versiones, sirve la revisada como vigente y la original
  sigue recordándose intacta. La ablación sin versiones pierde la
  original por construcción.
- La revisión es quirúrgica: cientos de hipótesis cambian de líder
  en el contexto cambiado y ninguna en el intacto; no es un reinicio.
- 39.497 episodios vividos por semilla entre los tres mundos y la
  fase B; abstenciones 1.558 en total al remedir los tres mundos.

## Límite sin maquillar
Sigue siendo una miniatura sintética con estructura de conceptos
exacta: no es lenguaje abierto ni un LLM, y no demuestra habilidad
general sin donante. La identidad de cada mundo se da como token,
así que la retención es disciplina de consolidación y versionado,
no descubrimiento de fronteras sin avisar; los mundos comparten la
superficie de símbolos pero no los significados, y no se afirma
transferencia positiva entre mundos. La retención del 100 % es
porque el artefacto guarda códigos y tablas completos: consolidar
no pierde nada, y eso es exactamente lo que se mide. La ley vive en
los módulos Python; el `.wspl` declara y protege, no escribe pesos
(compilar a pesos es etapa 5). Siguiente con puerta, sin encolar:
etapa 5, compilar lo aprendido a pesos, o etapa 6, lenguaje abierto.

Staging: `push-synthetic-etapa4-20270102/`, SHA-256 verificado, sin
workflows ni `data/nanowsp_key.npz`. Sin push ni commit: lo lanza el
agente del chat.
