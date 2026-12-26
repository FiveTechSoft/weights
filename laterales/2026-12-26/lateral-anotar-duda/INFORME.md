# Lateral anotar la duda (2026-12-26): PARCIAL en la puerta literal

Orden de Antonio: «Pues sigue, no te detengas, lanza agentes, pero yo
creo que estamos cerca y creo que ya casi tenemos todos los
ingredientes para conseguirlo». Pieza: anotar la duda, inferencia
cuando la ambigüedad es invisible, eje experiencias x ambigüedad con
inferencia más fuerte. Fuera de la cadena, ronda 187 intacta, sin
commit ni push, repo sin tocar. Puerta declarada en `PLAN.md` antes
de medir y validada con el MCP real por stdio,
`validate_plan kind='lateral'` **17/17** (`mcp_validate.json`).
Evidencia: `experiment.py`, `results.json`, `run.log`. CPU 1181,2 s
(objetivo declarado < 20 min, cumplido por poco).

Incidentes declarados, antes de medir y sin ver held-out: la primera
implementación del recocido (beta desde 0,6) colapsaba a uniforme en
la verosimilitud de vida —beta crítico medido ~0,7 en este modelo— y
el coste CPU superaba el presupuesto; se enmendó el plan (DAEM beta
0,85->1,0 en 50 iteraciones, prior 0,2->0,02, poda progresiva de
reinicios por verosimilitud de vida, float32) y se revalidó 17/17,
sin mover puerta ni celdas. La base B4 reproduce las cifras de la
lateral anterior a 1200 experiencias (Q10 63,8% mín 20,2; C2 85,6%
mín 55,8; Q25 13,0% frente a 12,7% por float32/tolerancia).

## Mundo y celdas

Hereda alias parciales: 48 símbolos, primario Z12 (4 alias/valor),
secundario oculto, clase suma mod 12 sin dar la ley, ruido 5%,
held-out 576 parejas nunca vividas, 20 semillas, vida anidada
1200/4800/19200 (el prefijo de 1200 reproduce la vida anterior).
Q10/Q25: alias parcial no observable q=0,10/0,25, accuracy esperada
exacta y techo oráculo modal. C2: remapeo completo por contexto
observable, ambos contextos. B5 candidato: mismo modelo K=16 y
mismo artefacto top-2 que B4 (624 B sin contexto, 720 B con
contexto); cambia solo la inferencia —20 reinicios estructurados
(filas por contexto, espectral), perturbados y aleatorios, alineación
de etiquetas entre contextos, DAEM, selección y poda solo por
verosimilitud de vida—. Sin ley, alias, secundarios ni q al aprendiz.

## Curva experiencias x ambigüedad (media 20 semillas, held-out)

| celda | techo | A tabla | B3 duro | B4 base | **B5 duda** | B5 mín |
|---|---|---|---|---|---|---|
| Q10 1200 | 81,1% | 7,8% | 55,5% | 63,8% | **77,0%** | 75,5% |
| Q10 4800 | 81,1% | 7,7% | 79,1% | 80,5% | **80,5%** | 79,5% |
| Q10 19200 | 81,1% | 7,3% | 81,1% | 80,9% | **81,0%** | 80,5% |
| Q25 1200 | 56,8% | 8,2% | 11,0% | 13,0% | **44,8%** | 40,6% |
| Q25 4800 | 56,8% | 7,9% | 8,7% | 55,7% | **55,5%** | 54,8% |
| Q25 19200 | 56,8% | 7,5% | 56,1% | 56,7% | **56,6%** | 56,3% |
| C2 1200 | 99,7% dada | 8,0% | 10,7% | 85,6% | **98,9%** | 90,5% |
| C2 4800 | 100% dada | 8,0% | 8,5% | 90,2% | **99,9%** | 99,4% |
| C2 19200 | 100% dada | 8,0% | 9,7% | 91,1% | **100,0%** | 99,7% |

Bytes B5 624/720 en todas las celdas (<= 4096 y <= A/2; A crece de
~1750 a 3472 B con la vida). Dolores B5/100: C2-1200 1,14;
Q10-4800 19,50 (techo 18,91); Q25-19200 43,35 (techo 43,18).
Controles: constante 7,3–8,2%; revuelto B5 8,6% Q10-4800 y 8,1%
C2-1200; pieza apagada = A cifra a cifra en 9 celdas x 20 semillas;
estructura dada C2 99,7/100/100%. CPU por ajuste: B5 1,8–7,3 s
frente a B4 1,0–2,3 s según celda (inferencia ~2–3x, no cobrada en
experiencias).

## Puerta literal: PARCIAL (cláusulas 1,3,4,5,6 sí; 2 no)

1. Q10-4800 B5 80,5% >= techo 81,1% - 5 ✓.
2. Q25-19200 B5 56,6% >= techo 56,8% - 7 ✓, pero B5 no supera a B4
   de la misma celda en +10 (56,6% frente a 56,7%) ✗.
3. C2-1200 B5 98,9% >= 90%, mín 90,5% >= 70%, dolores 1,14 <= 10 ✓.
4. Inferencia a igual vida ✓ por ambas vías: Q10-1200 +13,2 puntos
   sobre B4 (>= 8) y C2-1200 +13,3 puntos (>= 5).
5. Bytes y dolores ✓. 6. Controles ✓.
PARCIAL por la definición declarada (C2-1200 >= 90% y controles).

## Lectura: qué compra la inferencia y qué compra la vida

- **La inferencia compra, a igual vida, donde antes colapsábamos.**
  A 1200 experiencias B5 sube Q10 de 63,8% a 77,0% (a 4,1 puntos del
  techo, mín 75,5% frente a 20,2%: desaparecen las semillas
  colapsadas), Q25 del azar 13,0% a 44,8% (mín 40,6%), y C2 de
  85,6% a 98,9% (mín 90,5% frente a 55,8%), cruzando el 90% a igual
  bytes. Anotar la duda con inferencia fuerte —reinicios
  estructurados/espectrales, alineación, recocido— identifica los
  códigos que el EM base con 3 reinicios no encontraba. El colapso
  anterior era en gran parte óptimos locales, no imposibilidad.
- **La vida también compra, y a 4800 ya casi todo.** Con inferencia
  base, B4 llega a 80,5% en Q10-4800 y 55,7% en Q25-4800, a ~1
  punto del techo; a 19200 B4 y B5 coinciden en el techo. Por eso
  falla la cláusula 2: a vida larga no queda nada que la inferencia
  compre en q. La inferencia fuerte sustituye vida: B5 a 1200
  (77,0% Q10, 44,8% Q25) se acerca a lo que B4 necesita 4800 para
  lograr, y en C2 ni 19200 experiencias con base (91,1%, mín 77,8%)
  igualan a B5 a 1200 (98,9%, mín 90,5%): ahí la alineación de
  etiquetas compra lo que la vida no compra.
- Queda distancia al techo a 1200 en q (4,1 puntos Q10, 12,0 puntos
  Q25): con esta vida e inferencia aún no se identifica todo cuando
  la ambigüedad es invisible y fuerte; más vida lo cierra en este
  mundo.

## Límites honestos

- Estructura de arquitectura dada: forma factorizada código-pareja,
  K=16, contexto como bit limpio, un único secundario por símbolo,
  artefacto top-2. Lejos del lenguaje: no demuestra lenguaje ni
  escala, ni que gane en el mundo de la cadena (deriva/herencia).
- La inferencia fuerte cuesta ~2–3x CPU por ajuste y su selección es
  por verosimilitud de vida; a 1200 en Q25 aún queda a 12 puntos del
  techo. Qué pieza de B5 compra más (espectral, alineación,
  recocido, reinicios) no se ablacionó por separado.
- Bytes constantes por construcción; el artefacto top-2 puede ser el
  siguiente techo cuando el código verdadero necesite más de dos
  componentes por símbolo.

## Siguiente pieza propuesta (sin encolar, cadena elige)

Ablación interna de B5 (qué compra cada mecanismo) y llevar la
inferencia fuerte al mundo de la semilla con la puerta entera como
no-regresión; contexto más rico que un bit y secundarios múltiples
(top-2 insuficiente) como siguiente borrosidad. Nada encolado.
