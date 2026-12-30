# Informe pieza 1: códigos desde frases reales (2026-12-30)

**POSITIVO tras retorno y corrección, todo con MCP**
(`validate_plan` válido antes de medir en PLAN.md y en
PLAN-CORRECCION.md, más `server_info` y `round_status`;
ronda 187 intacta, nada encolado, sin push).

Fácil: esta vez las frases no las inventé con una ley.
Son 945 frases reales en español de los informes de las
laterales del 26 al 29. El aprendiz solo cuenta qué
palabras viven juntas (ventana ±4), elabora un código de
16 bytes por palabra (PPMI+SVD, int8) y con ese código
adivina la palabra enmascarada en frases selladas nunca
vividas, entre 8 candidatas de frecuencia parecida.

| Brazo | Sellado % |
|---|---:|
| candidato códigos reales | **45,8** |
| control revuelto mismos bytes | 13,9 |
| frecuencia | 12,85 |
| constante | 11,25 |
| azar | 12,5 |

Vocabulario medio 131,5 palabras, artefacto 2128 B,
I = 15,0. Determinismo repetido idéntico, 10 semillas,
200 preguntas selladas por semilla. Vecinos del código:
«sellado» cerca de alcance/revuelto/tabla/ood/bytes;
«modelo» cerca de artefacto/codigo/mcp/pesos. El código
guarda el vecindario real de la palabra.

Principal PARCIAL honesto: candidato 46,4% pero el
control de frecuencia daba 23,2% (>22) porque la ventana
de candidatas ±60 rangos cubría casi todo el vocabulario
de 131 palabras y no emparejaba. Corrección de una cosa,
misma puerta: ventana ±15 rangos; frecuencia cae a
12,85% (azar) y el candidato se mantiene 45,8%.

Límite honesto: corpus real pero pequeño y de dominio
técnico; I=15 es bajo porque 16 B por palabra para 131
palabras es caro frente a las recetas de ley (miles).
Adivinar palabra enmascarada entre 8 no es hablar español
abierto; palabra nueva sin vida no tiene código y se
rechaza. Lo que demuestra: el código atado desde frases
reales deduce contexto nunca vivido muy por encima del
azar y del revuelto; el coste en bytes por palabra es el
cuello a comprimir en la siguiente pieza, sin encolar.
