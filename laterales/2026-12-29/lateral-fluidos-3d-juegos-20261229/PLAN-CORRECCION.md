# Correccion: palpado activo en el mundo 3D (2026-12-29)

Principal PARCIAL honesto (results-principal.json): fluido
receta/aprendiz 100/100, videojuego 100/100, mundo 3D receta
100 pero aprendiz 87,55% bajo la puerta de 90: palpando al
azar el 45% de celdas quedan 2,2 mundos candidatos de media
y el voto entre ellos falla longitudes selladas. Retorno al
ultimo positivo (fluido y videojuego intactos, misma puerta
del PLAN.md sin mover) y correccion de una sola cosa: el
aprendiz 3D palpa activo con el mismo presupuesto de
experiencia (230 palpados): empieza con 60 celdas al azar y
despues elige siempre la celda donde los mundos candidatos
restantes mas discrepan, hasta agotar el presupuesto o
quedar un solo candidato. Nada mas cambia: mismos mundos,
misma familia, mismas consultas selladas, mismos bytes que
viajan (12, presupuesto de bytes a igual coste), mismos controles control_revuelto, tabla y
constante, misma metrica retenido_ood e I.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado (la cadena elige), repo intacto,
data/nanowsp_key.npz intacto. MCP real con validate_plan
kind='lateral' antes de medir la correccion: mcp.
Checkpoint: results.json (principal guardado en
results-principal.json). Presupuesto CPU segundos: 10
semillas, determinismo repetido. Parada declarada: una sola
correccion; si no cruza, veredicto PARCIAL honesto sin
seguir ajustando. Riesgos: el palpado activo usa la familia
declarada para elegir donde mirar (forma dada); sigue sin
ser navegacion 3D abierta. Siguiente pieza sin encolar:
descubrir la familia desde residuos, si la cadena elige.

## Puerta de la correccion (declarada antes, no se mueve)

La misma del PLAN.md, umbral_numerico en cada clausula,
medias de 10 semillas: brazos receta y aprendiz
retenido_ood >= 90% en los tres dominios;
control_revuelto, tabla y constante <= 65%; I > 0; rechazo
fuera de mundo >= 95% (umbral de metrica secundaria); 0
solapes vividos/sellados. POSITIVO si todo cruza, PARCIAL si
solo la receta, NEGATIVO en otro caso. Veredicto honesto
(veredicto), bytes declarados por dominio como en el
principal.
