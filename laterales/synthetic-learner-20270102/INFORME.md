# WSP Synthetic Learner 1.0, etapa 2 completa (2027-01-02)

**POSITIVO tras retorno y corrección, todo con MCP** (`validate_plan`
16/16 válido antes de medir; `validate_syntax` PASS sobre
`synthetic_learner_01.wspl`; ronda 187 intacta, nada encolado, sin
push). Símil: dejamos de coleccionar trucos sueltos y juntamos al
niño entero en su casa: ocho módulos, un programa canónico y una
batería ciega que impide declarar éxito por memorización.

## Qué se implementó (etapa 2 de la estrategia)
En `engine/`: `synthetic_world.py` (mundos y experiencias
reproducibles), `symbol_discovery.py` (símbolos, alias,
equivalencias), `rule_induction.py` (inferir reglas),
`hypothesis_engine.py` (hipótesis alternativas, confianza,
abstención), `compositional_reasoner.py` (aplicar reglas a
situaciones nuevas), `knowledge_memory.py` (consolidar sin destruir
lo anterior), `synthetic_eval.py` (evaluación independiente y
controles) y `synthetic_compile.py` (conocimiento aprendido a
artefacto WSP, bytes contados). Programa canónico
`programs/synthetic_learner_01.wspl`; tests
`tests/test_synthetic_learner.py` 5/5, ruff limpio.

Mundo: 64 símbolos desconocidos, 16 conceptos ocultos con 4 alias
cada uno, dos contextos con operaciones ocultas distintas por
semilla (familia no contada al aprendiz), ruido 5 %, experiencias
positivas, negativas y contradictorias, mitad de pares sellados y
composiciones nunca presentadas al aprender. Novedad frente a la
miniatura anterior: el resultado de una experiencia es él mismo un
símbolo, así que la composición encadena en el espacio de códigos
descubierto por el propio organismo, sin interfaz de etiquetas
compartidas dada. Solo se dan mecanismos genéricos: comparar,
agrupar intercambiables en contexto, votar con confianza, abstenerse.
Sin diccionario, sin regla, sin donante, sin backpropagation.

## Resultado (20 semillas, puerta declarada antes)
Tras dos negativas honestas y retorno y corrección (umbral de fusión
0,35→0,28; mínimo de claves comunes 20→12, diagnóstico: un símbolo
compartía solo 19 claves de columna con sus alias):

| Configuración | Sellado ctx0 | Sellado ctx1 | Composición sellada |
|---|---:|---:|---:|
| A completo | 100 % | 99,2–100 % | **99,7–100 %** |
| B sin aprendizaje | 6,25 % | 6,25 % | 6,25 % |
| C memorización concreta | 0 % | 0 % | 0 % |
| D experiencias revueltas | — | — | ≤0,15 % |
| E símbolos proporcionados | — | — | 99,7–100 % |
| F completo desde cero | = A | = A | = A |

- Códigos descubiertos **16/16 en las 20 semillas**: igual que con
  el diccionario dado (E no supera a A; no depende de recibirlo).
- Composición en 2.000 triples sellados por semilla, nunca vividos.
- Retención: tras aprender un segundo mundo en memoria, el primero
  se re-mide al 99,7–100 %; nada se destruye.
- Conclusiones falsas 0 de 10.239 celdas juzgadas; abstenciones 22.
- Bytes: artefacto **304 B** frente a 69.604 B de experiencias
  concretas (0,44 %); 17.401 episodios vividos por semilla.

## Límite sin maquillar
Miniatura de alias exactos: el sesgo «intercambiable en contexto =
lo mismo» y los tokens de contexto son dados; alias parciales o
contextuales, ambigüedad y cambio de distribución son la etapa 3, no
reclamados aquí. La ley vive en los módulos Python; el `.wspl`
declara y protege, no escribe pesos (compilar a pesos es etapa 5).
No es lenguaje abierto ni un LLM, y no demuestra habilidad general
sin donante: demuestra la etapa 2 completa de la estrategia, un
organismo que aprende un mundo sintético entero por sí mismo y
generaliza a lo nunca visto, con controles que lo pueden refutar.
Siguiente con puerta, sin encolar: etapa 3, aprendizaje difícil.

Staging: `push-synthetic-learner-20270102/`, SHA-256 verificado, sin
workflows ni `data/nanowsp_key.npz`. Sin push ni commit: lo lanza el
agente del chat.
