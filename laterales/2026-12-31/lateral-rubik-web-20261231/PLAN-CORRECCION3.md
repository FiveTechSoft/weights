# Correccion3 Rubik web dinamica (2026-12-31)

Retorno y correccion tras principal NEGATIVO (17,5%),
correccion1 NEGATIVA (pesos por posicion + beam: 2,5 ->
25,0%) y correccion2 NEGATIVA honesta (best-first guiado
por esos pesos: gen1 40,0% pero gen4 12,5%; la heuristica
lineal engana a la busqueda). Puertas anteriores no se
mueven y quedan registradas. Ultimo positivo firme:
permutaciones exactas 72/72 aprendidas de giros propios y
control_revuelto 0% en las tres piezas.

Una sola cosa cambia respecto al principal: el solver.
Beam guiado -> busqueda bidireccional exacta en el modelo
aprendido (BFS profundidad 4 desde resuelto, exploracion
propia, y BFS profundidad 4 desde la mezcla; se encuentran
en el medio), arnes declarado. Vida por lotes de 100 giros
propios como en el principal: tras cada lote se reescriben
permutaciones (72 bytes) y pesos heuristicos por posicion
(25 float16, generaciones BFS propia) y se mide el sellado.
gen0 = sin vivir (permutaciones identidad, pesos cero).
Total que viaja 122 bytes, igual en control_revuelto.
La constante sigue siendo no mover. Mejora mientras
aprende se mide gen0 -> final y curva por lote.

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
1. final resuelve >= 90% de las 40 mezclas.
2. control_revuelto resuelve <= 10%.
3. mejora mientras aprende: final >= gen0 + 30 puntos y
   pesos distintos entre generaciones.
4. determinismo identico al repetir el sellado final y
   pagina dinamica generada con datos reales.
5. I = (resolucion final - resolucion revuelto)/bytes x
   1000 y metrica secundaria declarados.
PARCIAL si cruzan 1 y 3. NEGATIVO en otro caso.
