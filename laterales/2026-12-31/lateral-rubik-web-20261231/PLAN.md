# Lateral Rubik web dinamica (2026-12-31)

Antonio el 2026-12-31: «Puede resolver cubo de rubik y ver
como lo hace dinamicamente desde web? Puede aprender y
modificar sus pesos para mejorar mientras lo hace?»
Pregunta: puede un aprendiz miniatura 2x2 aprender de sus
propios giros (sin maestro, sin gradientes), modificar sus
pesos conforme aprende, resolver mezclas selladas nunca
vividas, y verse dinamicamente en una pagina del libro web
con los pesos cambiando en vivo.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 600 maximo.
Parada declarada: no se ajustan semillas, reglas ni
umbrales tras ver resultados; veredicto honesto (veredicto).
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Mundo y brazos (declarado antes)

Cubo 2x2, 24 pegatinas, giros generadores U/R/F y sus
inversos y dobles deducidos componiendo la permutacion
aprendida. Familia declarada (cada giro es una permutacion
de pegatinas, como en el lateral Rubik POSITIVO del
2026-12-29); valores descubiertos de la propia vida.

Vida (self-play): el aprendiz aplica giros al azar a su
cubo y vive transiciones (estado, giro, estado). Tras cada
lote de 100 transiciones reescribe sus pesos: las 3
permutaciones (72 bytes que viajan) se identifican por
consistencia (que posicion origen explica siempre cada
pegatina destino) y un vector heuristico de 6 pesos float16
(12 bytes) se ajusta por ridge en formula cerrada (sin
gradientes) sobre sus propios caminos de vuelta al estado
resuelto, para guiar la busqueda. Pesos totales que viajan:
84 bytes, igual en aprendiz y control_revuelto (mismos
bytes barajados). constante: no mover / giro fijo, como
suelo. Presupuesto de bytes a igual coste declarado.

Retenido_ood sellado: 40 mezclas de 8 giros con semillas
9000.. nunca vividas, identicas entre brazos. Resolver =
busqueda en anchura/beam guiada por la heuristica aprendida
sobre el modelo de permutaciones aprendido (la busqueda es
arnes declarado, no vive en los pesos), tope de nodos
declarado en el experimento. Brazos: (A) aprendiz final;
(B) control_revuelto (permutaciones y heuristica barajadas,
mismos bytes); (C) aprendiz tras el primer lote (pesos
tempranos); (D) constante. metrica_secundaria: nodos
expandidos por mezcla resuelta y tasa de resolucion por
lote de vida (curva de aprendizaje); umbral de metrica
secundaria declarado: resolucion final >= temprana + 30
puntos para hablar de mejora mientras aprende.
Umbral_numerico en cada clausula de la puerta.

## Pagina dinamica (parche/, no aplicado)

parche/docs/rubik_dinamico.md (capitulo del libro),
parche/examples/rubik_selfplay.py (ejemplo stdlib,
--quick) y parche/scripts/rubik_dinamico.html (pagina
autonoma sin dependencias: red del cubo animada, se mezcla
y se resuelve paso a paso en el navegador, barras de los
6 pesos heuristicos y contador de permutaciones
identificadas actualizandose tras cada lote de vida;
nivel online D = corre en el navegador). La pagina se
verifica extrayendo su nucleo JS y ejecutandolo en node
si esta disponible, o con chequeo estatico declarado.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, en sellado:
1. aprendiz final resuelve >= 90% de las 40 mezclas.
2. control_revuelto resuelve <= 10%.
3. mejora mientras aprende: final >= temprana + 30 puntos
   (metrica secundaria) y pesos distintos entre lotes.
4. determinismo identico al repetir el sellado y pagina
   dinamica generada con datos reales del experimento.
5. I = (resolucion aprendiz - resolucion revuelto)/bytes
   x 1000 y metrica secundaria declarados.
PARCIAL si cruzan 1 y 3. NEGATIVO en otro caso. Riesgos:
familia de permutaciones dada, valores descubiertos;
busqueda en el arnes, no en los pesos; 2x2 no es 3x3;
heuristica lineal miniatura, no LLM general. Siguiente
pieza sin encolar: 3x3 con orientacion y heuristica por
patrones aprendida de caminos propios.
