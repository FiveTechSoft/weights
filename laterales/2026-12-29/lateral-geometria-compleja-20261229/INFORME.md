# Geometria compleja: frases y musica desde ahi (2026-12-29)

**Principal PARCIAL 4/5 honesto, POSITIVO 5/5 tras retorno
y correccion, todo con MCP** (`validate_plan` 17/17 en
PLAN.md antes de medir y 17/17 en PLAN-CORRECCION.md antes
de re-medir; ronda 187 intacta, nada encolado, sin commit
ni push).

Facil: escalamos la lapida (24 nodos) a una forma mucho
mas compleja: centro mas 6 anillos concentricos de radios
480/raiz2^k, 24 angulos por anillo cada 15 grados con hueco
al sur en cada anillo: **139 nodos y 139 palabras**. Dentro
viven a la vez cuadrado y octogono, las estrellas {24/5}
(salto 75 grados) y {24/7} (salto 105 grados), el espejo
norte-sur y el giro de 90 grados. Las frases nacen de
relaciones calculadas de las coordenadas; la musica, del
mismo recorrido: caminar la estrella {24/5} bajando anillos
y volviendo, angulo a grado pentatonico, anillo a registro
por octavas, bajo alberti, cadencia al centro.
I = (sellado% - revuelto%) / bytes que viajan x 1000.

| Brazo | Bytes | Generacion | Juicio | Sellado OOD | I |
|---|---:|---:|---:|---:|---:|
| Receta geometrica | 16 | 100,0% | 100,0% | **100,0%** | 3389,4 |
| Aprendiz (583 frases vividas) | 1166 | 99,9% | 99,97% | **99,93%** | 46,4 |
| Revuelto (mismos bytes) | 16 | 41,7% | 49,83% | 45,77% | — |
| Tabla memorizada | 9328 | 0,0% | 49,88% | 24,94% | — |
| Constante | 1 | 0,0% | 50,12% | 25,06% | — |

Medias de 10 semillas; generacion 300 y juicio 600 por
semilla sobre 13.549 parejas selladas nunca vividas ni
enumeradas en la receta (0 solapes verificado). Alcance:
**16.926 frases distintas deducibles en 16 bytes,
1057,9 combinaciones/byte**. Rechazo del hueco sur y de
palabra desconocida: 100% en receta y aprendiz.

Musica desde la misma estructura: 133 notas de melodia,
666 notas totales con bajo alberti, 81,6 segundos a
100 bpm, 100% en escala pentatonica, cadencia al centro.
MIDI formato 1, 3 pistas, division 480, 6082 bytes,
reparseado con 666 note-ons exactos; MP3 piano sintetizado
(armonicos con envolvente percusiva) 1.959.854 bytes,
duracion verificada 81,6 s. Entregados:
`~/workspace/your_files/geometria-compleja-20261229.mid`
y `~/workspace/your_files/geometria-compleja-20261229.mp3`
(copia MIDI en scratch; regenerable con `python3
experiment.py`, que recrea tambien un WAV intermedio).

Correccion honesta: el principal ya cruzaba las frases
(receta 100,0%, aprendiz 99,93%), pero la clausula de
musica fallo: el registro por anillo sumaba semitonos
cromaticos y la melodia salia de la escala declarada
(results-principal.json). Retorno y correccion, una cosa:
registro por octavas segun anillo, misma puerta validada
por MCP antes de re-medir; cifras de frases identicas y
musica 100% en escala.

Ejemplos sellados (semilla 0):

- «tejado» esta dentro de «noche».
- «pan» y «acantilado» comparten radio.
- «oasis» esta dentro de «instante».
- Recorrido que suena, en palabras: espejo, nieve,
  instante, libro, memoria, molino, arbol, aldea...

Limite honesto: la receta geometrica, las plantillas, el
algebra y la escala pentatonica se dan (forma dada); las
palabras se atan por nosotros con permutacion por semilla
y su significado no aporta —revuelto cae a 45,77%—.
Mundo miniatura de 139 nodos, no espanol abierto ni LLM
real; el gusto musical no se mide. Lo demostrado: la
misma organizacion geometrica compleja genera y juzga
frases selladas y compone la melodia, con alcance de
16.926 frases en 16 bytes. Siguiente pieza sin encolar:
descubrir la receta desde frases vividas sin darla, si la
cadena elige.
