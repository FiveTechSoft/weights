# Lateral Go inteligencia (2026-12-29)

Antonio el 2026-12-29 10:30 CET: «usalo para obtener
inteligencia» — el juego Go. Escala comun de hoy: **I =
(retenido_ood% - control_revuelto%) / bytes que viajan x
1000**, mas alcance = combinaciones deducibles / bytes.
Pregunta: de reglas minimas y partidas propias, sin
trampas, emerge organizacion que deduce posiciones nunca
vividas —legalidad, captura y territorio— en Go miniatura.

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

Go miniatura 4x4, dos colores, sin ko (declarado: la
legalidad medida excluye ko/superko y puntuacion final con
prisioneros; territorio = region vacia adyacente a un solo
color). Oraculo del mundo aplica las reglas; el aprendiz
NO las conoce: juega partidas propias intentando jugadas
al azar, el mundo acepta o rechaza y muestra el tablero
resultante y, al final, el territorio. Sin trampas: solo
anota transiciones vividas (tablero, jugador, jugada,
legal, tablero resultante) y territorios de fin de partida.

Aprendiz: busca en una familia de hipotesis declarada
—adyacencia 4 u 8, capturar grupos rivales con libertades
<= 0 o <= 1 tras la jugada, orden captura-antes-que-
suicidio o suicidio-antes, suicidio prohibido o permitido,
conectividad de region vacia 4 u 8 y territorio si adyacente
a <= 1 color o a exactamente 1— la que reproduce exactas
las transiciones y territorios vividos. Forma de familia
dada, valores descubiertos de la propia vida; limite
declarado. Artefacto que viaja: hipotesis codificada en
8 bytes (tablero, adyacencia, umbral captura, orden,
suicidio, conectividad territorio, regla territorio, ko
ausente). control_revuelto: mismos 8 bytes con la
adyacencia permutada al azar por semilla (geometria
barajada). constante: clase mayoritaria vivida. Tabla que
memoriza: guarda transiciones vividas empaquetadas
(9 bytes por transicion) y ante lo no visto responde la
clase mayoritaria; bytes declarados a igual contabilidad.
Presupuesto de bytes: revuelto y artefacto declaran los
mismos bytes que viajan. metrica_secundaria: alcance
teorico tablero-jugada-jugador 3^16 x 16 x 2 y coste de
vida en intentos/partidas; umbral de metrica secundaria
declarado: se reporta con valores > 0, sin cruce en la
puerta salvo clausula 5.

Tareas selladas identicas entre brazos por semilla:
posiciones de partidas con semillas distintas, nunca
vividas; preguntas balanceadas por clase de resultado
(ilegal, legal sin captura, captura 1, captura >= 2) para
legalidad+captura exacta, y por clase (negro, blanco,
neutro) para territorio por punto vacio. Umbral_numerico
en cada clausula.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas:
1. retenido_ood legalidad+captura >= 95% balanceado.
2. retenido_ood territorio >= 90% balanceado.
3. control_revuelto y constante <= 65% en legalidad+
   captura y <= 65% en territorio.
4. tabla que memoriza <= 65% en legalidad+captura pese a
   viajar con >= 100x los bytes del artefacto.
5. I y alcance/byte declarados con bytes que viajan, vida
   en intentos y partidas, e hipotesis elegida por semilla.
PARCIAL si cruzan 1 y 3. NEGATIVO en otro caso. Veredicto
honesto (veredicto). Riesgos: tablero 4x4, sin ko, familia
de hipotesis dada, territorio de region y no puntuacion
completa; Go real 19x19 con ko y estrategia queda fuera:
esto mide deducir reglas, no jugar bien. Siguiente pieza
sin encolar: aprendiz que proponga la familia desde
relaciones de adyacencia sin declararla, y fuerza de juego
contra rival en 5x5/9x9.
