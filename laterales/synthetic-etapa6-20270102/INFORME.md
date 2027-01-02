# WSP Synthetic Learner 1.0, etapa 6 (2027-01-02)

**POSITIVO, todo con MCP** (`validate_plan` 17/17 válido antes de
medir; `validate_syntax` PASS sobre `synthetic_learner_05.wspl`;
`round_status` consistente, siguiente 188; ronda 187 intacta, nada
encolado, sin push). Símil: el niño sale de su casa de juguete a la
calle real. Ya no hay símbolos inventados: son palabras de verdad,
de 9.516 frases reales en español de nuestros informes. Descubre
solo qué significa cada palabra por la compañía que lleva, aprende
la ley del plural y la del género como mapas en ese espacio, y las
compone en raíces que nunca vivió en ninguna de las dos:
sellado → sellada → selladas, sin que nadie le enseñe el paso
intermedio.

## Qué se añadió (etapa 6 de la estrategia: lenguaje abierto)
Sin operaciones nuevas para el lenguaje. Nuevo módulo
`engine/synthetic_language.py`: códigos de palabra descubiertos de
las frases vividas (PPMI+SVD en forma cerrada, int8, 16 bytes por
palabra, vocabulario 4.000); pares morfológicos presentes en el
vocabulario vivido (plural +s/+es: 201 pares; género -o→-a: 84
pares; el patrón superficial es dado y declarado, los pares y su
ley no); ley de cada relación inducida por ridge en forma cerrada
en el espacio de códigos (mapa 16×16); composición blanda
género→plural a través del vector código, sin decodificar la
palabra intermedia; memoria de relaciones con un slot por ley
(aprender la segunda deja la primera byte-idéntica); abstención
para palabras nunca vividas (sin código, se rechaza, no inventa).
`synthetic_eval.py` gana `run_language/run_language_seed`;
programa canónico `programs/synthetic_learner_05.wspl`; tests
16/16 (14 anteriores + 2 de etapa 6), ruff limpio con la config
del repo. Sondas exploratorias previas, declaradas en el PLAN: un
mapa de transición a la palabra siguiente no superó la similitud
de contexto cruda (negativo, descartado: retorno y corrección
hacia leyes de relación); offsets funcionaban, ridge mejor.

## Resultado (20 semillas, puerta declarada antes)
Cada pregunta: 1 objetivo entre 8 candidatas de frecuencia
parecida; azar 12,5 %. Frases vividas 8.124, selladas 1.392;
pares sellados 30 % por semilla; composición con raíces excluidas
de AMBOS entrenamientos (ningún par componente fue vivido).

| Medida | Resultado | Identidad (sin ley) | Revuelto | Frecuencia |
|---|---:|---:|---:|---:|
| Plural sellado | **57,6 %** | 37,8 % | 12,5 % | 5,2 % |
| Género sellado | **51,0 %** | 39,0 % | 13,1 % | 4,4 % |
| Composición género→plural, raíz sellada | **74,4 %** | 34,4 % | — | — |

- Puerta cruzada entera: plural ≥50 %, género ≥42 %, cada ley
  ≥ identidad +5 puntos (plural +19,8, género +11,9), revuelto
  ≤20 %, frecuencia ≤25 %, composición ≥40 % y ≥ identidad +10
  (+40,0), retención byte-idéntica y puntuación intacta 20/20,
  abstención en palabras nunca vividas 100 %, bytes del modelo
  64.512 frente a 1.189.840 de la tabla de co-ocurrencia (5,4 %,
  puerta <25 %), determinismo repetido idéntico.
- Vecinos del código descubierto: «web» cerca de
  libro/docs/pública/vigila; el código guarda el vecindario real.
- La composición supera a cada ley por separado: componer dos
  mapas aprendidos en blando acierta más que aplicar uno solo,
  porque el objetivo final (femenino plural) queda más lejos del
  punto de partida y la identidad apenas ayuda (34,4 %).

## Límite sin maquillar
Español de dominio técnico de nuestros propios informes, no
español abierto general. El patrón morfológico superficial
(+s/+es, -o→-a) es dado por el diseñador y cargado en la
declaración; lo descubierto son los códigos, los pares presentes
y la ley en el espacio de códigos. Elegir entre 8 candidatas no
es hablar ni generar: no hay generación abierta todavía, y los
triples de composición son escasos (24 raíces). La ley vive en
Python+numpy (`synthetic_language.py`); el `.wspl` declara y
protege, no escribe pesos. Siguiente con puerta, sin encolar:
generación abierta con rechazo fuera de mundo y juicio ciego
(barrio 4), o relaciones semánticas no morfológicas descubiertas
sin patrón dado.

Staging: `push-synthetic-etapa6-20270102/`, SHA-256 verificado,
sin workflows ni `data/nanowsp_key.npz`. Sin push ni commit: lo
lanza el agente del chat.
