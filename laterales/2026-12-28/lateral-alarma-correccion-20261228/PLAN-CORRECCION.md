# Corrección 1: familia constante en la biblioteca

Retorno y corrección desde el PARCIAL de PLAN.md (resultados
en results.json, puerta no movida): cláusulas 1, 2 y 4
ciertas —cada deriva corrige >= 93,2%, mezcla OOD 99,46%,
alarmas producto/xor/constante 100/95,4/100%, falsa alarma
0,75%, escalada innecesaria sin cambio 3,25%—; la 3 falló:
etiquetas medias de mezcla 81,3 > 60 y 55,3% de
siempre_etiquetar (147,0), ahorro 44,7%. Diagnóstico medido:
el coste lo dominan las tablas de 600 etiquetas en xor y en
constante (60 de los 81 puntos de la mezcla); intercambio y
umbral escalan a 96-102, sin cambio y coeficiente gastan
9,1 y 9,7. La constante es una forma degenerada que la
biblioteca de 47 omitía: tiene A+0B y 0A+B pero ninguna
constante c, así que una deriva constante solo podía
corregirse memorizando la tabla entera. Xor sigue fuera y
sigue costando 600: eso no se maquilla.

UNA cosa corregida, nada más: biblioteca de 47 a 59
candidatas añadiendo las 12 constantes c (c en 0..11) al
final, empate sigue prefiriendo heredada. Bytes: 544 +
59x12 = 1252 B <= 1536 B. Mismo mundo, escenarios, mezcla
70/5, silueta 384, umbral chi2 24,725, sonda programada 6
con mismas reglas, biblioteca 96 = 48+48 aceptación
validación >= 85%, tabla hasta total 600, comparadores
siempre_etiquetar y solo_alarma con la misma biblioteca
nueva, controles sin cambio/uniforme nula/control_revuelto
conceptual, rechazo fuera de mundo 5 prompts, retenido_ood
144 celdas sin calibrar umbrales, Presupuesto de bytes a
igual coste 1252 B <= 1536 B, supervivencia y dolores
metrica_secundaria con umbral metrica_secundaria: dolores
<= 15/100 y supervivencia >= 90% en el brazo corregido.
Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit ni push, nada_encolado,
data/nanowsp_key.npz intacto. MCP real validate_plan
kind='lateral' antes de medir, checkpoint
results-correccion.json, presupuesto CPU segundos.

## Puerta corrección (misma de PLAN.md, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula:
1. Corrección: OOD sin cambio >= 99%, cada deriva >= 90%,
   mezcla >= 98% y >= mezcla siempre_etiquetar - 1 punto.
2. Detección: alarma producto >= 90%, xor >= 90%, constante
   >= 99%; sin cambio <= 5%; cada invisible <= sin cambio +
   3 puntos; escalada innecesaria sin cambio <= 10%.
3. Etiquetas: mezcla candidata <= 60 y <= 50% de
   siempre_etiquetar; sin cambio <= 15 y coeficiente <= 15;
   solo_alarma en las tres invisibles <= 60% OOD cada una.
4. Uniforme nula alarma <= 5%; bytes <= 1536; rechazo 100%;
   determinismo exacto salvo cpu_seconds; umbral
   metrica_secundaria: dolores <= 15/100 y supervivencia
   >= 90% en el brazo corregido.
PARCIAL si cada deriva >= 85%, rechazo 100% y ahorro de
etiquetas de mezcla >= 30%. NEGATIVO en otro caso.
Veredicto honesto (veredicto). Parada declarada (parada): no
se ajustan umbrales, biblioteca, sonda, mezcla ni ensayos
tras ver resultados; si no cruza, otra corrección de una
sola cosa o veredicto honesto final.
Riesgos: los de PLAN.md; añadir constantes no ayuda a xor
ni a formas fuera no degeneradas, que seguirán costando
tabla ~600; la biblioteca crece por familia declarada, no
por la forma concreta del ensayo (las 12 constantes, no
solo la 0). Siguiente pieza sin encolar según dónde rompa.
