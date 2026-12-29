# Correccion laberinto inteligencia (2026-12-29)

Principal PARCIAL honesto (results.json): receta 100%,
aprendiz 56,6% frente a puerta >= 90%, revuelto 0%,
constante/tabla 5,3%. Causa medida: de 27 adyacencias no
vividas la restriccion de arbol deduce 10,5; quedan ~16
libres y cada una mueve muchas distancias exactas, asi
que muestrear completaciones a ciegas acierta poco. El
aprendiz ademas desperdiciaba informacion vivida: las 200
distancias de consultas vividas restringen lo libre y no
se usaban.

Retorno al ultimo positivo (receta y controles cruzaron)
y correccion de una sola cosa, puerta nueva declarada
antes de medir sin mover la original: el aprendiz usa
tambien las distancias vividas como restriccion y busca
exacto sobre las adyacencias libres tras la deduccion
por arbol —enumera los subconjuntos que forman arbol y
conserva solo los compatibles con las 200 distancias
vividas; vota entre los supervivientes—. Misma vida
(85% adyacencias, 200 consultas), mismo artefacto que
viaja: el mapa completado destilado en 26 bytes.
control_revuelto, constante y tabla sin cambio.
retenido_ood, umbral_numerico como en PLAN.md.
Presupuesto de bytes a igual coste: aprendiz y revuelto
26 bytes que viajan, receta 8, tabla 600.
metrica_secundaria: I, alcance/byte y supervivientes
compatibles, con umbral de metrica secundaria declarado:
se reporta con valores > 0. Fuera de la cadena,
sin_tocar_cadena, ronda 187 intacta, sin_push —sin commit
ni push por el agente lateral—, nada_encolado, MCP
validate_plan
kind='lateral' antes de medir, checkpoint
results-correccion.json, parada y veredicto honesto,
riesgos y siguiente pieza sin encolar como en PLAN.md.

Puerta correccion POSITIVO si todo, medias 10 semillas:
1. retenido_ood receta >= 99%.
2. retenido_ood aprendiz corregido >= 90%.
3. control_revuelto y constante <= 40%.
4. tabla <= 40% con >= 20x bytes del aprendiz.
5. I y alcance/byte y supervivientes declarados.
PARCIAL si cruzan 1 y 3. NEGATIVO en otro caso.
