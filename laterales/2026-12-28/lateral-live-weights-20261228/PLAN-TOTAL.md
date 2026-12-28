# Lateral live-weights: protocolo de edición mínima (2026-12-28)

Antonio el 2026-12-28 21:55 CET: revisa código
github.com/Aero-by-AI/live-weights y veamos cómo aplicarlo
y desde MCP también, todo con nuestro MCP. Revisión de
solo lectura, sin ejecutar código de terceros ni cargar
pesos suyos. Licencia AGPL-3.0 (parches Gufo MIT): no se
copia código; se prueba la idea con código propio.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit ni push, nada_encolado, repo weights
intacto, sin tocar roadmap, tests/test_wsplang_model_fails.py
ni workflows, data/nanowsp_key.npz intacto. MCP real del
repo usado por stdio con validate_plan kind='lateral' antes
de medir, más server_info y round_status de solo lectura;
propuesta de mejora MCP anotada sin tocar el repo.
Checkpoint: results.json. Presupuesto CPU segundos: 4000
ensayos por escenario, 3 escenarios, determinismo repetido.

## Mundo, política y comparadores

Peldaño nivel 4 heredado A + 2B mod 12, A,B clases 0..11,
ruido 5% reemplazo uniforme en etiquetas. Escenarios:
sin cambio (edición espuria), coeficiente A+3B (edición
verdadera), forma A+2B+AB (candidata equivocada).
Candidata: coeficiente elegido con sonda de 6 etiquetas
emparejadas, como en etiquetas mínimas. retenido_ood:
acuerdo exacto con la ley verdadera en celdas de test
disjuntas de sonda y validación; azar 1/12 = 8,3%.
Presupuesto de bytes a igual coste: 544 B <= 1536 B.
Supervivencia y dolores metrica_secundaria: dolores =
100*(1-OOD mezcla), supervivencia = fracción con OOD
>= 85%, umbral metrica_secundaria: dolores <= 15/100 y
supervivencia >= 90%.

Política candidata, protocolo live-weights traducido:
validación sellada de 48 celdas disjuntas, control
aleatorio de 10 coeficientes al azar en las mismas
condiciones (la candidata debe batir al mejor aleatorio),
vecino intacto (otro peldaño sin deriva no se toca,
daño 0 por construcción y medido), robustez de fuerza
(coeficiente vecino no debe igualar), rollback byte-exacto
a la heredada si no pasa. Comparadores: ingenuo acepta
siempre la candidata; nunca_editar conserva la heredada;
control_revuelto: etiquetas barajadas en la sonda.
Rechazo fuera de mundo 100% en 5 prompts. Métricas por
escenario y mezcla 50% sin cambio + 25% coeficiente +
25% forma: OOD test, aceptación, falsa aceptación,
etiquetas gastadas, bytes.

## Puerta declarada antes de medir

POSITIVO si todo: (1) mezcla OOD protocolo >= ingenuo
+ 3 puntos y >= nunca_editar + 3 puntos; (2) falsa
aceptación sin cambio <= 10% frente a ingenuo 100% de
aceptación; (3) coeficiente verdadero aceptado >= 80%
con OOD >= 90%; (4) rollback byte-exacto 100% y vecino
daño 0; (5) rechazo 5/5 y determinismo exacto.
PARCIAL si mezcla gana a ambos pero alguna cláusula
falla. NEGATIVO si no gana a alguno. Sin mover puerta.

Riesgos declarados antes de medir: la validación sellada
gasta etiquetas; si mirar cuesta, el protocolo puede no
pagar. Nada encolado a la cadena; la cadena elige.
# Corrección 1: control aleatorio distinto de la candidata

Principal NEGATIVO según puerta: mezcla protocolo 68,49%
frente a ingenuo 81,64% y nunca 59,04%; aceptación del
coeficiente verdadero solo 41,25%. Causa medida: el
control aleatorio sorteaba coeficientes de la misma
familia y en ~57% de ensayos incluía el coeficiente
verdadero, empatando con la candidata y bloqueándola.
En live-weights el control es una dirección aleatoria,
distinta por construcción de la edición elegida.

Corrección de una sola cosa, misma puerta sin mover:
los 10 aleatorios se sortean sin la candidata. Todo lo
demás idéntico: mundo, sonda 6, validación sellada 48,
umbral 85%, rollback, comparadores, mezcla, bytes 544,
retenido_ood, control_revuelto conceptual, constante,
checkpoint results.json, metrica_secundaria dolores y
supervivencia, riesgos: validación gasta etiquetas.
sin_tocar_cadena, ronda 187 intacta, sin_push, nada
encolado a la cadena; la cadena elige. MCP validate_plan
kind='lateral' antes de medir la corrección.
