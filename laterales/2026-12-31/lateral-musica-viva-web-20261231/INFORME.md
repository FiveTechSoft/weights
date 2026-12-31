# Musica viva web (2026-12-31)

**POSITIVO 7/7, todo con MCP** (`validate_plan` 17/17 antes de
medir, mas `server_info` y `round_status` de solo lectura; ronda
187 intacta, nada encolado, sin push, repo intacto).

Facil: si. El modelo crea musica, aprende viviendo frases y su
melodia crece acorde: empieza con 4 notas y, conforme su acierto
cruza el umbral, desbloquea 8 notas con pausas, 16 con duraciones
y emocion, y 32 con segunda voz. Puedes seleccionar emocion
(alegre, triste, calmo, tenso), densidad de pausas y tempo, y sus
sesgos aprenden dinamicamente hacia tu eleccion. En la pagina se
escucha con audio del navegador y se ven los pesos moverse.

## Como aprende

Ley musical oculta (forma dada): el siguiente intervalo depende
del intervalo previo y la emocion; la pausa y la duracion, de la
posicion en el compas y la emocion; el tempo, de la emocion, con
10% de ruido. El aprendiz no conoce los valores: vive 200 frases
y tras cada una reescribe sus 138 pesos con ridge en formula
cerrada, sin gradientes ni maestro. Genera eligiendo la salida de
mayor peso, con rebote declarado en el borde del instrumento.

## Medido (sellado, semillas 9000.., 12.800 pasos nunca vividos)

| Medida | Pesos cero | Aprendiz | Revuelto mismos bytes |
|---|---:|---:|---:|
| Siguiente intervalo | 15,5% | **92,1%** | 24,2% |
| Pausa | 60,2% | **90,1%** | 60,4% |
| Duracion larga | 55,3% | **90,0%** | — |
| Constante (intervalo 0) | 11,2% | — | — |

- Crecimiento: validacion 90,8% tras 25 frases; etapas
  desbloqueadas en orden 0 -> 1 -> 2 -> 3 (4/8/16/32 notas,
  pausas, duraciones+emocion, segunda voz). Curriculo declarado,
  no emergencia espontanea afirmada.
- Emocion 4/4 en la direccion de la ley: intervalo medio alegre
  +0,16 > triste -0,22; pausas calmo 50% > tenso 25%; tempo tenso
  150 > calmo 84 bpm; duraciones largas triste 75% > alegre 25%.
- Adaptacion: objetivo pausas 45% y tempo 100 bpm desde alegre
  (30,2% esperado, 132 bpm); tras 20 frases de realimentacion,
  45,0% y 100,0 bpm, error reducido 99,998%, pesos cambiando en
  cada frase.
- Pagina: nucleo JS identico al verificado en node (sellado JS
  92,1%, identico al Python), determinismo 2/2, autocontenida
  sin red, 11.788 B, audio WebAudio, botones de emocion y
  deslizadores de pausa y tempo.
- Artefacto: 138 pesos float16 = 276 B, I = 246,1. CPU 0,4 s.

## Parche (sin aplicar, espera cierre 187)

- `parche/examples/musica_viva.py` solo stdlib, `--quick`
  verificado (etapas 0-3, sellado 92,4% en la prueba rapida).
- `parche/docs/musica_viva.md` capitulo del libro.
- `parche/docs/libro/musica-viva.html` pagina dinamica con
  audio, nivel online D (corre en el navegador).

## Limite honesto

Miniatura diatonica: ley y rasgos dados, valores descubiertos
viviendo frases de un mundo simulado declarado. La emocion es una
condicion de la ley, no un sentimiento; no es un compositor
general y no se mide gusto. La web publica sigue antigua hasta
aplicar el parche al cierre de la 187.

Siguiente pieza sin encolar: aplicar el parche al cierre 187
junto al web-libro y avisar a Antonio al verse online.
