# Synthetic Learner: generación con juicio ciego (2027-01-02)

**POSITIVO tras retorno y corrección, todo con MCP**
(`validate_plan` 17/17 válido antes de medir; `validate_syntax`
PASS sobre `synthetic_learner_06.wspl`; `round_status` consistente,
siguiente 188; ronda 187 intacta, nada encolado, sin push).
Símil: el niño ya no elige la respuesta entre ocho tarjetas; la
dice él, y un juez que no sabe quién habló puntúa lo dicho.

## Retorno y corrección declarado
Sondas previas negativas honestas: la continuación libre palabra a
palabra en espacio de códigos no superó al control revuelto
(exactitud y juez de bigramas sellados), y reordenar por bigramas
vividos era memorización que dominaba la medida. Retorno al último
positivo, las leyes de la etapa 6, y una cosa cambiada: generar
componiendo género→plural en blando y decodificar en vocabulario
abierto de 4.000 palabras, sin candidatas dadas, en raíces nunca
vividas en ninguna de las dos leyes (47 triples, 15 sellados por
semilla, 20 semillas, códigos dim 64 descubiertos de 8.159 frases
vividas).

## Juicio ciego
Juez independiente con códigos descubiertos solo de las 1.398
frases selladas, que el aprendiz nunca vivió. Recibe las formas
generadas anonimizadas y mezcladas, sin etiqueta de brazo, y
puntúa forma femenina plural, similitud semántica con la forma
verdadera en su espacio y atestación sellada. Desanonimizado solo
tras puntuar.

| Brazo | Forma fem. plural | Semántica juez | Atestada | Exacta |
|---|---:|---:|---:|---:|
| Aprendiz | **77,3 %** | **0,140** | 85,0 % | 1,0 % |
| Identidad | 9,3 % | 0,252 | 60,7 % | 0 % |
| Revuelto | 41,3 % | 0,051 | 76,7 % | 0 % |
| Frecuencia | 0 % | 0,074 | 100 % | 0 % |

Puerta cruzada entera: forma ≥65 % (77,3), ≥ identidad +40
(+68,0), ≥ revuelto +25 (+36,0), semántica ≥ revuelto +0,05
(+0,089), abstención 100 % en raíces nunca vividas, retención
byte-idéntica 20/20, determinismo repetido idéntico. Ejemplos
semilla 0: honesto→declaradas, escrito→falsas, exacto→otras,
propio→mismas. Tests 17/17, ruff limpio con la config del repo.
Modelo 264.192 bytes frente a 1.194.144 de la tabla.

## Límite sin maquillar
Generar una forma con concordancia no es hablar libre: la
continuación libre quedó negativa en sonda y la forma exacta solo
acierta 1,0 %; genera la clase correcta, no aún la palabra
correcta. La identidad conserva más semántica de la raíz (0,252)
porque no se mueve. Español técnico de nuestros informes, patrón
morfológico superficial dado como en etapa 6; códigos, pares y
leyes descubiertos. La ley vive en Python+numpy; el `.wspl`
declara y protege, no escribe pesos. Siguiente con puerta, sin
encolar: decodificación exacta con códigos más finos o generación
de frase corta con concordancia completa.

Staging: `push-synthetic-generacion-20270102/`, SHA-256
verificado, sin workflows ni `data/nanowsp_key.npz`. Sin push ni
commit: lo lanza el agente del chat.
