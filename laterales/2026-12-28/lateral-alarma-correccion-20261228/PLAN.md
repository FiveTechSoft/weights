# Lateral alarma silueta + corrección mínima automática (2026-12-28)

Antonio el 2026-12-28 14:05 CET: siguiente, estrategia
retorno y corrección hasta que aparezca el positivo, siempre
esta estrategia. Último positivo preservado main 4004634:
silueta POSITIVO 4/4 (alarma sin etiquetas emparejadas para
derivas que deforman la sombra, producto 99,8% con 96
salidas sueltas, xor desconocida 95,7% con 384; formas
uniformes coeficiente/intercambio/umbral invisibles a
cualquier N; la silueta alarma, no corrige). Antes, etiquetas
mínimas main 78b62f0: 6 emparejadas corrigen coeficiente,
96 eligen forma conocida de biblioteca de 47, ~600 tabla si
forma fuera. Esta pieza une ambas: alarma por silueta +
corrección mínima automática solo del peldaño; cuando la
sombra es uniforme y no alarma, sonda emparejada mínima
programada de 6 etiquetas que escala solo si hace falta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit ni push, nada_encolado, repo weights
intacto, sin tocar roadmap, MCP del repo,
tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo usado por
stdio con validate_plan kind='lateral' antes de medir, más
server_info y round_status de solo lectura. Checkpoint:
results.json. Presupuesto CPU segundos: 2000 ensayos por
escenario y brazo, 7 escenarios, biblioteca 47 candidatas
sobre rejilla de 144 celdas, con repetición para
determinismo.

## Mundo, política y comparadores

Mismo peldaño nivel 4: A,B clases 0..11 uniformes
independientes, salida mod 12, ruido 5% reemplazo uniforme,
heredada A + 2B. Escenarios: sin cambio, coeficiente A+3B,
intercambio 2A+B, umbral A+2B+6[B>=6] (tres invisibles por
silueta), producto A+2B+AB, xor A+2B+(A xor B) fuera de
biblioteca, constante 0 (visibles). Mezcla declarada para
coste medio: 70% sin cambio y 5% cada una de las 6 derivas
(la deriva es rara; se reporta también por escenario sin
mezclar). retenido_ood: acuerdo exacto de la tabla/forma
final con la ley verdadera sobre las 144 celdas, nunca usado
para calibrar umbrales; azar 1/12 = 8,3%. Presupuesto de
bytes a igual coste: 544 B tabla heredada + 564 B siluetas
cuantizadas 47x12 = 1108 B <= 1536 B. Supervivencia y
dolores metrica_secundaria derivada: dolores =
100*(1-OOD medio de la mezcla), supervivencia = fracción de
ensayos de la mezcla con OOD final >= 85%, con umbral
metrica_secundaria: dolores <= 15/100 y supervivencia >= 90%
en el brazo corregido.

Política candidata, un chequeo por ensayo:
(1) Silueta: 384 salidas sueltas (sin emparejar, coste
separado de las etiquetas), alarma chi-cuadrado frente a
uniforme > 24,725 (cuantil 99% chi2 11 gl, mismo umbral del
positivo); veredicto desconocida por bondad de ajuste frente
a la mejor silueta de biblioteca, solo reportado.
(2) Si alarma: pedir etiquetas emparejadas de biblioteca,
96 = 48 elegir entre 47 candidatas + 48 validar; aceptar la
elegida solo si validación >= 85% (aceptación absoluta del
positivo); si validación < 85%, tabla por mayoría de celda
reutilizando etiquetas hasta un total de 600 emparejadas,
reserva heredada en celdas no vistas. Solo se reescribe este
peldaño; el resto congelado.
(3) Si no alarma: sonda emparejada mínima programada de 6
etiquetas. Puntuar los 12 coeficientes A+cB sobre las 6. Si
el mejor es la heredada con >= 5/6, quedarse. Si el mejor
coeficiente tiene >= 5/6 y ventaja >= 3 sobre la heredada,
aceptar ese coeficiente (corrección de 6). En otro caso
escalar a la biblioteca de 96 y, si valida < 85%, tabla
hasta total 600 como en (2).
Comparadores con los mismos escenarios y ensayos:
siempre_etiquetar (96 de biblioteca en cada chequeo, tabla
hasta 600 si valida < 85%, sin silueta ni sonda);
solo_alarma (silueta 384 y corrección solo si alarma, sin
sonda programada: debe fallar en invisibles); nada (quedarse
con la heredada). Controles: sin cambio (falsa alarma y
escalada innecesaria), uniforme nula (salidas uniformes
puras, alarma <= 5%), control_revuelto conceptual: barajar
pares no cambia la silueta; rechazo fuera de mundo 100%
exigido en 5 prompts como en los positivos. Métricas por
escenario y mezcla: alarma, desconocida, escalada,
etiquetas emparejadas gastadas media, OOD final medio,
dolores, supervivencia; salidas sueltas 384 por chequeo en
brazos con silueta, declaradas aparte, no cuentan como
etiquetas.

Predicción falsable: producto/xor/constante alarman y se
corrigen con 96/600; coeficiente se corrige con la sonda de
6 casi siempre sin escalar; intercambio/umbral no alarman
pero la sonda de 6 no encaja con ningún coeficiente y escala
a 96, corrigiendo; sin cambio casi nunca escala. Resultado
esperado: corrección >= 90% en cada deriva con etiquetas
medias de mezcla muy por debajo de siempre_etiquetar.

## Puertas (declaradas antes, no se mueven)

POSITIVO si todo, umbral_numerico en cada cláusula:
1. Corrección: OOD final medio sin cambio >= 99%, cada
   deriva >= 90%, mezcla >= 98%; mezcla candidata >= mezcla
   siempre_etiquetar - 1 punto.
2. Detección y falsas alarmas: alarma producto >= 90%, xor
   >= 90%, constante >= 99%; alarma sin cambio <= 5%;
   alarma de cada invisible <= alarma sin cambio + 3 puntos;
   escalada innecesaria sin cambio (etiquetas > 6) <= 10%.
3. Etiquetas: media de mezcla candidata <= 60 etiquetas y
   <= 50% de la media siempre_etiquetar; media sin cambio
   <= 15 y coeficiente <= 15; solo_alarma en coeficiente,
   intercambio y umbral <= 60% OOD cada una (la sonda
   programada es necesaria, no decorativa).
4. Uniforme nula alarma <= 5%; bytes <= 1536; rechazo fuera
   de mundo 100%; determinismo exacto al repetir salvo
   cpu_seconds; umbral metrica_secundaria: dolores <= 15/100
   y supervivencia >= 90% en el brazo corregido.
PARCIAL si cada deriva corrige >= 85%, rechazo 100% y ahorro
de etiquetas de mezcla >= 30% frente a siempre_etiquetar.
NEGATIVO en otro caso. Veredicto honesto (veredicto).
Parada declarada (parada): no se ajustan umbrales, N de
silueta, sonda, formas, mezcla ni ensayos tras ver
resultados; si PARCIAL/NEGATIVO, retorno y corrección:
diagnosticar, volver al último positivo y corregir UNA cosa
por vez con puerta nueva declarada antes, hasta positivo o
3 correcciones.
Riesgos: A,B uniformes aproxima la distribución real nivel
3; biblioteca contiene producto/intercambio/umbral por
construcción, xor y constante fuera; salidas sueltas se
cuentan aparte porque en el organismo mirar puede costar
vida, aquí solo se declara el número (384 por chequeo);
mezcla 70/5 es declarada, por eso también cifras por
escenario; cinco peldaños no son lenguaje; supervivencia
derivada del OOD, no medida en régimen semilla.
Siguiente pieza sin encolar según dónde rompa.
