# Lateral Rubik inteligencia (2026-12-29)

Antonio el 2026-12-29 10:31 CET: «cubo de rubik». Escala
comun de hoy: **I = (retenido_ood% - control_revuelto%) /
bytes que viajan x 1000**, mas alcance = combinaciones
deducibles / bytes. Pregunta: de giros vividos, sin
trampas, emerge organizacion que deduce estados nunca
vividos del cubo miniatura 2x2.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas.
Parada declarada: no se ajustan semillas ni umbrales tras
ver resultados; veredicto honesto. Retorno y correccion:
si una clausula no cruza, volver al ultimo positivo,
cambiar una cosa con puerta nueva declarada antes en
PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Mundo y brazos (declarado antes)

Cubo 2x2: 24 pegatinas, 6 colores, giros U, R, F y sus
inversos. Oraculo del mundo aplica la geometria; el
aprendiz NO la conoce: vive transiciones (estado de
colores, giro, estado resultante) de paseos aleatorios y
solo anota eso. Sin trampas: no ve coordenadas, cubitos
ni permutaciones verdaderas.

Aprendiz: para cada giro generador U, R, F y cada posicion
destino, busca las posiciones origen cuyo color coincide
siempre con el color destino tras el giro en lo vivido;
elige la primera consistente y declara cuantas quedaron
unicas. Los inversos se deducen invirtiendo la permutacion
aprendida. Forma de familia dada —cada giro es una
permutacion de pegatinas—, valores descubiertos de la
propia vida; limite declarado. Artefacto que viaja:
3 permutaciones x 24 posiciones x 1 byte = 72 bytes.
control_revuelto: mismos 72 bytes con cada permutacion
barajada al azar por semilla. constante: color mayoritario
vivido en cada posicion. Tabla que memoriza: guarda
estados vividos empaquetados (24 bytes por estado) y ante
lo no visto responde constante; bytes declarados a igual
contabilidad. Presupuesto de bytes: revuelto y artefacto
declaran los mismos bytes que viajan. metrica_secundaria:
alcance = estados del 2x2 (3.674.160) / bytes, y coste de
vida en transiciones; umbral de metrica secundaria
declarado: se reporta con valores > 0, sin cruce en la
puerta salvo clausula 5.

Tareas selladas identicas entre brazos por semilla:
mezclas de 10 giros desde resuelto con semillas distintas,
nunca vividas como secuencia; predecir las 24 pegatinas
exactas (acierto por pegatina y estado exacto). Umbral_
numerico en cada clausula.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas:
1. retenido_ood por pegatina >= 95%.
2. estado exacto sellado >= 90%.
3. control_revuelto y constante <= 65% por pegatina.
4. tabla que memoriza <= 65% pese a viajar con >= 100x
   los bytes del artefacto.
5. I y alcance/byte declarados con bytes que viajan, vida
   en transiciones y posiciones unicas por semilla.
PARCIAL si cruzan 1 y 3. NEGATIVO en otro caso. Veredicto
honesto (veredicto). Riesgos: cubo 2x2, familia permutacion
dada, deducir estado no es resolver el cubo ni hallar
secuencia optima; 3x3 con orientacion queda fuera.
Siguiente pieza sin encolar: aprendiz que proponga la
familia desde residuos e inverso para resolver en pocos
giros estados sellados.
