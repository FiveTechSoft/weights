# Correccion2 Rubik web dinamica (2026-12-31)

Retorno y correccion tras principal NEGATIVO (17,5%) y
correccion1 NEGATIVA honesta (pesos por posicion, beam 32:
gen0 2,5% -> gen4 25,0%, revuelto 0%, determinismo
identico; puertas anteriores no se mueven y quedan
registradas). Ultimo positivo: permutaciones exactas 72/72
de giros propios y pesos que mejoran 2,5 -> 25,0; el cuello
es el beam, que poda el camino correcto.

Una sola cosa cambia respecto a correccion1: la busqueda.
Beam 32 -> best-first A* (f = profundidad - valor de los
pesos) sobre el modelo aprendido, presupuesto declarado de
20000 nodos expandidos por mezcla, profundidad maxima 12.
Pesos (25, generaciones BFS propia <=3..<=6), sellado,
controles y umbrales identicos a correccion1. La constante
sigue siendo no mover.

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
