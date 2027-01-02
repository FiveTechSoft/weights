# Synthetic Learner: generación exacta (2027-01-02)

**POSITIVO, todo con MCP** (`validate_plan` 16/16 válido antes de
medir; `validate_syntax` PASS sobre `synthetic_learner_07.wspl`;
`round_status` consistente, última ronda 187; ronda 187 intacta,
nada encolado, sin push). Símil: el niño ya no dice «una palabra
de esas»; dice la palabra: honesto -> honestas, exacto -> exactas,
en raíces que nunca vivió en ninguna de las dos leyes.

## Retorno y corrección declarado
Sondas previas negativas honestas: códigos semánticos más finos
(dim 16-192, ventana 1-8, vocabulario 2.000-6.000, lambda,
residuo de identidad) dejaron la exacta en 0-1,3 %, con la forma
verdadera en rango mediano ~250 entre 4.000: el código semántico
lleva la clase, no la identidad de la raíz. Retorno al último
positivo (leyes género->plural compuestas en blando, vocabulario
abierto, raíces selladas de ambas leyes, juez ciego) y una cosa
cambiada: canal de forma descubierto de la ortografía vivida
(bigramas de caracteres, IDF + SVD, dim 32) junto al semántico
(dim 32), peso de forma 4, códigos conjuntos int8 de
64 bytes/palabra, el mismo coste que la generación anterior.
47 triples, 15 sellados por semilla, 20 semillas, códigos
descubiertos de 8.223 frases vividas; juez solo con las 1.412
frases selladas, brazos anonimizados y mezclados.

| Brazo | Exacta | Forma fem. plural | Semántica juez |
|---|---:|---:|---:|
| Aprendiz | **97,7 %** | **100 %** | **0,983** |
| Identidad | 2,3 % | 2,3 % | 0,187 |
| Revuelto | 0 % | 52,0 % | 0,080 |
| Frecuencia | 0 % | 0 % | 0,074 |
| Solo-semántico | 0,3 % | 82,0 % | 0,133 |

Puerta cruzada entera: exacta >= 80 % (97,7), >= identidad +50
(+95,3), >= revuelto +50 (+97,7), >= solo-semántico +50 (+97,3),
forma >= 90 % (100), abstención 100 % en raíces nunca vividas,
retención byte-idéntica 20/20, determinismo repetido idéntico,
modelo 264.192 bytes < 25 % de la tabla (1.201.056). Identidad y
revuelto llevan el mismo canal de forma: la cercanía ortográfica
sola no genera la exacta, hace falta la ley. Tests 18/18, ruff
limpio con la config del repo.

## Límite sin maquillar
Generar la forma exacta de una raíz vivida no es hablar libre ni
inventar palabras fuera del vocabulario vivido: decodifica el
vecino más cercano entre 4.000 palabras vividas, así que una
forma nunca vivida como palabra no puede salir. Español técnico
de nuestros informes, patrón morfológico superficial dado como en
etapa 6; códigos semánticos y de forma, pares y leyes
descubiertos. La ley vive en Python+numpy; el `.wspl` declara y
protege, no escribe pesos. Siguiente con puerta, sin encolar:
generar formas no atestiguadas como palabra (decodificar la
cadena, no el vecino) o frase corta con concordancia completa.

Staging: `push-synthetic-exacta-20270102/`, SHA-256 verificado,
sin workflows ni `data/nanowsp_key.npz`. Sin push ni commit: lo
lanza el agente del chat.
