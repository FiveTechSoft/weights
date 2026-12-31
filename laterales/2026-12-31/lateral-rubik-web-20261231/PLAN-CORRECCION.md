# Correccion Rubik web dinamica (2026-12-31)

Retorno y correccion tras principal NEGATIVO honesto
(beam 32 + heuristica lineal de 6 rasgos: sellado 17,5%,
revuelto 0%, determinismo identico; puerta principal no se
mueve y queda registrada). Ultimo positivo: permutaciones
aprendidas de giros propios, 72/72 posiciones unicas ya en
el primer lote de 100 transiciones, y control_revuelto 0%.

Una sola cosa cambia: los pesos heuristicos. En vez de 6
rasgos globales ajustados a caminos aleatorios, 25 pesos
(sesgo + un peso por posicion de pegatina correcta, float16,
50 bytes; total que viaja 72+50=122 bytes, igual en
control_revuelto) ajustados por ridge en formula cerrada
sin gradientes sobre la exploracion propia del modelo
aprendido: BFS desde resuelto en su propio modelo
(self-play en el modelo, sin maestro externo), estados con
distancia exacta conocida por su propia busqueda.
Generaciones: gen0 pesos cero; gen1 BFS profundidad <=3;
gen2 <=4; gen3 <=5; gen4 <=6. Tras cada generacion los
pesos se reescriben y se mide el mismo sellado. La busqueda
beam 32 profundidad maxima 10 y el arnes no cambian; la
constante sigue siendo no mover.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real con
validate_plan kind='lateral' antes de medir: mcp.
Checkpoint: results.json. Presupuesto CPU segundos: 600.
Parada declarada: sin ajustar semillas ni umbrales tras ver
resultados; veredicto honesto (veredicto). Brazos: aprendiz
por generaciones, control_revuelto mismos bytes,
constante. retenido_ood: las mismas 40 mezclas selladas de
8 giros semillas 9000.. del principal, nunca vividas.
metrica_secundaria: nodos por mezcla y curva por
generacion; umbral_numerico en cada clausula. presupuesto de bytes a igual coste declarado.
nada encolado a la cadena; la cadena elige. riesgos: familia de permutaciones
dada y valores descubiertos; BFS de exploracion es arnes
declarado, la heuristica destilada en pesos guia el beam;
2x2 no es 3x3; no es LLM general. controles declarados.

## Puerta de la correccion (declarada antes, no se mueve)

POSITIVO si todo, en sellado:
1. gen4 resuelve >= 90% de las 40 mezclas.
2. control_revuelto resuelve <= 10%.
3. mejora mientras aprende: gen4 >= gen0 + 30 puntos y
   pesos distintos entre generaciones.
4. determinismo identico al repetir el sellado gen4 y
   pagina dinamica generada con datos reales.
5. I = (resolucion gen4 - resolucion revuelto)/bytes x
   1000 y metrica secundaria declarados.
PARCIAL si cruzan 1 y 3. NEGATIVO en otro caso.
