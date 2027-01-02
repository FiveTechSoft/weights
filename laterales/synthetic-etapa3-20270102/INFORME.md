# WSP Synthetic Learner 1.0, etapa 3 (2027-01-02)

**POSITIVO tras retorno y corrección, todo con MCP** (`validate_plan`
17/17 válido antes de medir; `validate_syntax` PASS sobre
`synthetic_learner_02.wspl`; ronda 187 intacta, nada encolado, sin
push). Símil: en la etapa 2 el niño aprendió su casa con nombres
claros; en la etapa 3 la casa se pone difícil de verdad: hay quien
solo aparece en un papel, palabras que cambian de significado según
la habitación, palabras ambiguas, reglas con excepciones, más ruido,
y a mitad de camino una habitación cambia su ley sin avisar. El niño
se adapta y no olvida la otra habitación.

## Qué se añadió (etapa 3 de la estrategia)
Sin operaciones nuevas para el lenguaje; crecen los módulos del
organismo donde el mundo difícil lo exige: `synthetic_world.py`
(mundo duro reproducible), `symbol_discovery.py` (códigos por
contexto alineados entre sí, con perfil de resultado y fusiones que
no puentean conceptos que se contradicen), `rule_induction.py`
(inductor por contexto con fiabilidad por símbolo, abstención y
adaptación a deriva), `hypothesis_engine.py` (decaimiento de votos
viejos por contexto) y `synthetic_eval.py` (batería dura y
controles). Programa canónico `programs/synthetic_learner_02.wspl`;
tests `tests/test_synthetic_learner.py` 8/8 (5 de etapa 2 + 3 de
etapa 3), ruff limpio con la configuración del repo.

Mundo duro (dado por el diseñador, declarado): 64 símbolos, 16
conceptos, dos contextos con leyes ocultas distintas por semilla,
ruido contradictorio 10 %, mitad de pares sellados, composiciones
nunca presentadas. Dificultades: alias parciales (frecuencia sesgada
y 8 símbolos que solo aparecen en un papel de entrada por contexto),
polisemia (8 símbolos significan otro concepto en el contexto 1, sin
avisar), homonimia (4 símbolos significan uno de dos conceptos al
azar en cada aparición y nunca aparecen como resultado), excepciones
(13 celdas por contexto rompen la ley con resultado fijo) y cambio
de distribución (tras la fase A, la ley del contexto 1 cambia en
silencio; las experiencias de fase B salen solo de pares ya vividos,
nunca de los sellados). Mecanismos genéricos dados: agrupar
intercambiables en contexto (ahora por contexto y también en el
papel de resultado), alinear espacios de códigos por solape de
símbolos, votar con confianza, medir fiabilidad por símbolo y
abstenerse con los no fiables, detectar deriva por error de
predicción y hacer decaer los votos viejos de ese contexto. Sin
diccionario, sin regla, sin donante, sin backpropagation.

## Resultado (20 semillas, puerta declarada antes)
Tres negativas honestas y retorno y corrección, una cosa cada vez:
v1, símbolos restringidos puenteaban conceptos indistinguibles en su
único papel (ctx1 51,1 % en semilla 0) → perfil de resultado; v2, la
similitud de resultado vive en otra escala y el umbral compartido
bloqueaba toda fusión (4,8 %) → umbral propio 0,08; v3, 15/20
semillas cruzaban y 5 fallaban porque el homónimo puenteaba sus dos
conceptos por transitividad → fusión de grupos bloqueada si algún
par cruzado se contradice fuertemente. V4:

| Configuración | Sellado ctx0 | Sellado ctx1 | Composición sellada |
|---|---:|---:|---:|
| A completo | 88,0–100 % | 96,8–100 % | **87,8–100 %** |
| B sin aprendizaje | 6,25 % | 6,25 % | 6,25 % |
| C memorización concreta | 0 % | 0 % | 0 % |
| D experiencias revueltas | — | — | 0–0,05 % |
| E símbolos proporcionados | — | — | 93,8–100 % |
| F completo desde cero | = A | = A | = A |
| G ablación código global (etapa 2) | — | — | 0,5–27,2 % |

- Pureza de códigos en símbolos limpios **100 % en ambos contextos,
  las 20 semillas**; 20–23 códigos (16 conceptos más homónimos y
  símbolos sueltos con código propio).
- Polisemia: sellado en pares con símbolo polisémico **95,4–100 %**,
  frente a **2,2–35,7 %** de la ablación con código global de la
  etapa 2: los códigos por contexto se ganan el sitio.
- Homonimia honesta: en pares sellados con homónimo, abstención o
  confianza baja en el **96,9–100 %**; los no fiables detectados son
  7–10 por semilla (los 4 homónimos en ambos contextos, casi siempre
  exactos).
- Cambio de distribución: tras el cambio silencioso de ley, ctx1
  cae a **4,4–11,9 %**; el organismo detecta la deriva (error
  88,7–95,7 % en las experiencias nuevas), hace decaer los votos
  viejos de ese contexto y recupera **95,8–100 %** sellado, con ctx0
  idéntico a la fase A en las 20 semillas: adaptación sin olvido.
- Conclusiones falsas 14 de 10.563 celdas juzgadas; abstenciones
  2.256 en total.
- Bytes: artefacto **521 B** frente a 67.416 B de experiencias
  concretas (0,77 %); 11.028 episodios de fase A y 5.826 de fase B
  por semilla.

## Límite sin maquillar
Sigue siendo una miniatura sintética con estructura de conceptos
exacta bajo las condiciones duras: no es lenguaje abierto ni un LLM,
y no demuestra habilidad general sin donante. Los homónimos nunca
aparecen como resultado por construcción, y la deriva es un cambio
completo de ley en un contexto, no deriva semántica gradual. Los
tokens de contexto y los mecanismos genéricos son dados; alias,
códigos por contexto, leyes, excepciones y composición se descubren
de las experiencias. La ley vive en los módulos Python; el `.wspl`
declara y protege, no escribe pesos (compilar a pesos es etapa 5).
Siguiente con puerta, sin encolar: etapa 4, aprendizaje acumulativo
de varios mundos sucesivos con contradicciones e hipótesis
revisables, o etapa 5, compilar lo aprendido a pesos.

Staging: `push-synthetic-etapa3-20270102/`, SHA-256 verificado, sin
workflows ni `data/nanowsp_key.npz`. Sin push ni commit: lo lanza el
agente del chat.
