# Lateral juegos grandes: Go 9x9 con ko + ajedrez completo (2026-12-29)

Antonio el 2026-12-29 10:58 CET: «sigue construyendo mas
y mas complejas», «lo mas complejas que puedas». Compleja
2: escalar los dos juegos de hoy a su forma grande. Escala
comun: **I = (retenido_ood% - control_revuelto%) / bytes
que viajan x 1000**, mas alcance = combinaciones
deducibles / bytes (en Go, log10 por lo inmenso).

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

GO GRANDE: tablero 9x9 (antes 4x4 sin ko), dos colores,
con ko simple (no repetir la posicion anterior), captura,
suicidio prohibido, territorio = region vacia adyacente a
un solo color. El aprendiz NO conoce las reglas: vive
transiciones intentando jugadas sobre posiciones densas
aleatorias y partidas propias, el mundo acepta o rechaza
y muestra el tablero resultante y el territorio; la vida
incluye al menos 20 transiciones donde el ko decide
(declarado: muestreo activo hasta verlas, sin decirle la
regla). Busca en familia de hipotesis declarada
—adyacencia 4 u 8, captura con libertades <= 0 o <= 1,
orden captura-antes o suicidio-antes, suicidio prohibido
o permitido, ko ausente/simple/superko-posicion-anterior,
conectividad territorio 4 u 8, territorio adyacente a
<= 1 o exactamente 1 color— la que reproduce exactas las
transiciones y territorios vividos. Artefacto: hipotesis
en 10 bytes. control_revuelto: mismos bytes, adyacencia
permutada. constante: clase mayoritaria. Tabla que
memoriza: transiciones vividas empaquetadas (14 bytes por
transicion 9x9) y ante lo no visto clase mayoritaria.

AJEDREZ COMPLETO: 8x8 con todas las reglas de movimiento:
peon doble paso inicial, captura al paso, enroque corto y
largo con derechos y casillas atacadas, promocion a
Q/R/B/N, seguridad del rey propio, jaque, mate y ahogado.
El aprendiz vive ejemplos etiquetados legal/ilegal de
partidas aleatorias desde la posicion inicial mas
posiciones construidas donde las reglas especiales deciden
(declarado, sin decirle la regla), y descubre patrones por
pieza (paso/rayo/salto/bloqueo, peon avanza a vacio y
captura en diagonal, compartido vacio/enemigo salvo
contradiccion, como la correccion positiva de hoy) mas
interruptores especiales buscados en familia declarada:
doble paso si/no, al paso si/no, enroque si/no, promocion
solo-dama o las cuatro, rey propio puede quedar en jaque
si/no. Artefacto: patrones + interruptores, bytes
declarados a 14 bits por patron mas 1 byte de especiales.
control_revuelto: mismos bytes, patrones permutados entre
piezas. constante: siempre ilegal. Tabla que memoriza:
ejemplos vividos empaquetados, ante lo no visto ilegal.

Presupuesto de bytes: revuelto y artefacto declaran los
mismos bytes que viajan. metrica_secundaria: alcance
Go log10(3^81 x 81 x 2)/bytes y ajedrez preguntas
6 piezas x 64 x 63 mas especiales /bytes, coste de vida;
umbral de metrica secundaria declarado: se reporta con
valores > 0, sin cruce en la puerta salvo clausula 5.
Tareas selladas identicas entre brazos por semilla,
posiciones nunca vividas, balanceadas por clase:
Go legalidad+captura exacta (ilegal/legal/captura1/
captura>=2, con subclase ko) y territorio por punto;
ajedrez legalidad (incluye especiales y lejos), captura,
jaque, mate/ahogado. Umbral_numerico en cada clausula.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas:
1. retenido_ood Go legalidad+captura >= 95% balanceado,
   subclase ko >= 90%, territorio >= 90%.
2. retenido_ood ajedrez legal >= 98%, captura >= 95%,
   jaque >= 95%, mate/ahogado >= 90%, especiales >= 90%.
3. control_revuelto y constante <= 70% en cada tarea.
4. tabla que memoriza <= 70% en Go y ajedrez pese a
   viajar con >= 100x los bytes del artefacto.
5. I y alcance/byte por juego y combinado, bytes que
   viajan, vida, hipotesis/patrones por semilla.
PARCIAL si cruzan 1 y 3 o 2 y 3. NEGATIVO en otro caso.
Veredicto honesto (veredicto). Riesgos: familia de
hipotesis y forma de representacion dadas, valores
descubiertos; Go 19x19, superko completo, puntuacion con
prisioneros y estrategia quedan fuera; ajedrez sin
valoracion ni juego contra rival, tablas y repeticion
fuera. Esto mide deducir reglas completas, no fuerza.
Siguiente pieza sin encolar: Go 19x19 y familia propuesta
desde residuos; ajedrez fuerza contra rival debil.
