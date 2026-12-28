# Lateral etiquetas mínimas y cambio de forma (2026-12-28)

Antonio el 2026-12-28 11:57 CET: siguiente, estrategia
retorno y corrección hasta positivo. Último positivo:
corrección mínima ley peldaño alto 100% con 96 etiquetas
(main 012b0b4). Dos preguntas: ¿cuántas etiquetas mínimas
hacen falta? ¿y si la ley cambia de forma, no solo de
coeficiente? Peldaño nivel 4: A,B clases 0..11 uniformes
(base 100,0% medida en el positivo), heredada A + 2B mod 12,
ruido de etiqueta 5%, retenido exacto sobre 144 celdas,
544 B que viajan. Fuera de cadena, ronda 187 intacta, nada
encolado, sin commit/push. Puertas declaradas antes en
PLAN.md / PLAN-CORRECCION.md / PLAN-CORRECCION2.md, cada una
validada MCP validate_plan 17/17 antes de medir
(server_info/round_status solo lectura). Determinismo de la
curva exacto.

## (1) Curva: mínimo 6 etiquetas, no 96

Mitad elegir coeficiente, mitad validar con rollback, 4000
ensayos por N. Acierto retenido / coeficiente exacto
aceptado:

- N=2: 59,2% / 55,0%. N=4: 87,6% / 86,0% (media cruza
  85%, exactitud no cruza 90%).
- **N=6 (3+3): 96,3% / 95,8% — mínimo según puerta.**
- N=8: 98,8% / 98,5%. N=12: 99,8%. N=24 en adelante:
  100,0% en 4000/4000. N=96 reproduce el positivo 100,0%.

Las 96 del positivo eran ~16 veces más de lo necesario:
elegir entre 12 coeficientes es elegir entre 12 llaves, y
cada etiqueta descarta casi todas.

## (2) Cambio de forma: la corrección vieja no basta

96 etiquetas 48+48, 1000 ensayos por forma. Nada /
corrección vieja (solo coeficiente) / biblioteca de 47
formas declaradas / final:

- Intercambio 2A+B: 8,3 / 8,3 / **100,0** / 100,0%.
- Producto A+2B+AB: 27,8 / 27,8 / **100,0** / 100,0%.
- Umbral B>=6: 50,0 / 50,0 / **99,9** / 99,8%.
- Fuera de biblioteca, xor: 13,9 / 13,5 / 33,6 con
  aceptación relativa (13,9 con absoluta, rollback) /
  **97,6%** con tabla por mayoría de celda, total 600
  etiquetas, mismos 544 B.

Lectura fácil: si la forma nueva está en el catálogo de
formas conocidas, 96 etiquetas la eligen casi siempre. Si
no está, ninguna elección de catálogo la inventa; hay que
memorizar la tabla del peldaño (144 celdas) y eso cuesta
~600 etiquetas. El coste de adaptarse es el tamaño de lo
que cambió: coeficiente 6, forma conocida 96, forma
desconocida 600.

## Veredictos, sin mover puertas

- Principal: **PARCIAL**. Cláusulas 1-3 ciertas; la 4 falló:
  barajado producto 54,3% > 25% (aceptar si mejora a lo
  heredado, que ya vale 27,8%, deja pasar formas a medias).
- Corrección 1 (aceptación absoluta validación >=85%):
  **PARCIAL**. Biblioteca dentro 99,5-99,9%, fuera final
  97,6%, pero barajado producto 45,4%: barajar etiquetas
  conserva su distribución y la silueta de la salida
  identifica la forma verdadera en ~1/4 de ensayos.
  Hallazgo lateral: la distribución de etiquetas solas ya
  lleva información de la forma.
- Corrección 2 (control nulo de verdad, etiquetas uniformes
  sin relación ni silueta, puerta declarada antes):
  **POSITIVO 4/4**. Biblioteca dentro 99,5-100,0%, fuera
  vieja/biblioteca 13,9% y final tabla 97,6%, control
  uniforme producto 29,0% frente a nada 27,8% (no compra
  nada), constante 5,6%, rechazo fuera de mundo 5/5, 544 B.

## Límites sin maquillar

A,B uniformes e independientes aproxima la distribución
real de clases nivel 3; la biblioteca contiene las formas
dentro por construcción —mide elegir forma conocida, no
descubrirla—; la tabla xor memoriza 144 celdas, no aprende
la forma; cinco peldaños no son lenguaje; supervivencia
derivada. La silueta marginal como señal queda anotada, no
explotada: podría bajar aún más las etiquetas en formas
sesgadas, o delatar deriva sin etiquetas emparejadas.

## Siguiente pieza sin encolar

Deriva detectada por silueta sin etiquetas emparejadas;
biblioteca que crece sola cuando la tabla se repite
(extraer forma de la tabla memorizada, estilo CAD); o las
tres puertas en la semilla larga si la cadena lo elige.
