# Compleja 3D: poliedros, capas, frases y música (2026-12-29)

**Principal PARCIAL 4/5 honesto, POSITIVO 5/5 tras retorno
y corrección, todo con MCP** (`validate_plan` 17/17 en
PLAN.md antes de medir y 17/17 en PLAN-CORRECCION.md antes
de re-medir; ronda 187 intacta, nada encolado, sin commit
ni push).

Fácil: de la forma plana de 139 nodos a una esfera
geodésica en 3D. Centro más 4 capas esféricas de radios
640/√2^k, cada capa la subdivisión geodésica de frecuencia
3 del icosaedro: 92 direcciones por capa, **369 nodos**.
Dentro viven a la vez el icosaedro y su dual el
dodecaedro, las aristas geodésicas, el salto2, la
antípoda, el espejo ecuatorial, el giro de 72° de la
simetría quíntuple, y los anillos radiales misma dirección
entre capas. Las frases nacen de relaciones calculadas de
las coordenadas 3D; la música, del mismo recorrido: órbita
del giro72 bajando y subiendo capas, longitud a grado
pentatónico, capa a registro por octavas, bajo alberti,
cadencia al centro.
I = (sellado% − revuelto%) / bytes que viajan × 1000.

| Brazo | Bytes | Generación | Juicio | Sellado OOD | I |
|---|---:|---:|---:|---:|---:|
| Receta geométrica 3D | 20 | 100,0% | 100,0% | **100,0%** | 3502,0 |
| Aprendiz (1535 frases vividas) | 3070 | 99,31% | 99,69% | **99,5%** | 22,7 |
| Revuelto (mismos bytes) | 20 | 10,17% | 49,76% | 29,96% | — |
| Tabla memorizada | 24560 | 0,0% | 50,0% | 25,0% | — |
| Constante | 1 | 0,0% | 50,0% | 25,0% | — |

Medias de 10 semillas; generación 350 y juicio 700 por
semilla, balanceados por las 7 relaciones selladas, sobre
89.782 parejas selladas nunca vividas ni enumeradas en la
receta (0 solapes verificado). Alcance: **93.500 frases
distintas deducibles en 20 bytes, 4675,0
combinaciones/byte** (la forma plana daba 16.926 en 16 B,
1057,9/byte: la 3D multiplica el alcance por byte ×4,4).
Rechazo fuera de mundo (palabra desconocida / polo exacto
inexistente): 100% en receta y aprendiz. Determinismo
repetido: cifras idénticas salvo cpu_seconds.

Música desde la misma estructura: 65 notas de melodía,
326 notas totales con bajo alberti reparseadas del MIDI,
40,8 segundos a 100 bpm, 100% en escala pentatónica,
cadencia al centro. MIDI formato 1, 3 pistas, división
480, 3025 bytes; MP3 piano sintetizado 817.677 bytes,
duración verificada 40,8 s. Entregados:
`~/workspace/your_files/compleja3d-20261229.mid` y
`~/workspace/your_files/compleja3d-20261229.mp3` (copia
MIDI y WAV intermedio en scratch, locales regenerables con
`python3 experiment.py`).

Corrección honesta: el principal ya cruzaba la receta
(100,0%), pero el aprendiz generaba 73,97%: el transporte
radial de antípoda/espejo/giro72 desde la capa externa no
conservaba la capa y producía objetivos en capa
equivocada; además el recorrido musical partía del
vértice-eje, punto fijo del giro72, y la órbita no se
movía (results-principal.json). Retorno y corrección, una
cosa por defecto, misma puerta validada por MCP antes de
re-medir: transporte ida y vuelta a la misma capa y
recorrido desde fuera del eje. Aprendiz a 99,5% sellado.

Ejemplos sellados (semilla 0):

- «relampago roja» esta dentro de «serpiente azul».
- «ocaso azul» esta al doble de radio que «fuego verde»,
  misma direccion.
- «trigo verde» es antipoda de «humo azul».
- «mariposa roja» gira 72 grados hasta «serpiente roja».
- Recorrido que suena, en palabras: sendero roja, balcon
  azul, faro roja, mesa roja, tortuga azul, sendero roja…

Límite honesto: la receta geométrica, las plantillas y el
álgebra se dan (forma dada); las expresiones se atan por
nosotros con permutación por semilla y su significado no
aporta —revuelto cae a 29,96%—. Mundo miniatura de 369
nodos, no español abierto ni LLM real; la escala
pentatónica se da y el gusto no se mide. Lo demostrado:
la misma organización 3D compleja genera y juzga frases
selladas y compone la melodía, con alcance de 93.500
frases en 20 bytes. Siguiente pieza sin encolar: descubrir
la receta 3D desde frases vividas sin darla, si la cadena
elige.
