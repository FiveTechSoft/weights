# Lateral Go self-play (2026-12-31)

Antonio el 2026-12-31: «Puede aprender a jugar a go?»
tras el ajedrez self-play positivo. Pregunta: puede un
jugador miniatura de Go jugar contra si mismo, aprender
solo de los resultados de sus propias partidas (sin
maestro, sin gradientes, formula cerrada) y mejorar de
forma medida en partidas selladas nunca vividas, frente a
su base y a un control revuelto.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 600 maximo.
Parada declarada: no se ajustan semillas, reglas ni
umbrales tras ver resultados; veredicto honesto.
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Mundo y brazos (declarado antes)

Go 7x7 completo en reglas esenciales declaradas: negro
mueve primero, captura de grupos sin libertades, suicidio
ilegal, ko simple (no repetir la posicion anterior), pasar
permitido, fin con dos pases seguidos o tope de 80 medias
jugadas; puntuacion por area (piedras mas territorio vacio
rodeado por un solo color) con komi 6,5 para blanco,
tambien al tope con fronteras sin cerrar contando neutras,
declarado como limite.

Jugador: evaluacion lineal de la posicion (perspectiva
negro) con 8 rasgos dados (forma): diferencia de piedras,
diferencia de territorio, diferencia de prisioneros,
influencia (vacios adyacentes a cada color), grupos en
atari (rivales menos propios), piedras centrales, grupos
(rivales menos propios) y piedras de borde, cada uno con
su escala declarada en el codigo. Eleccion voraz a 1 jugada
sobre la evaluacion tras mover, con pasar como opcion de
evaluacion actual; epsilon=0,15 de exploracion en vida y
epsilon=0 en sellado. Pesos iniciales cero (gen0 = mover
al azar entre legales, pasar incluido con baja probabilidad
declarada en codigo).

Vida (self-play): 3 generaciones x 120 partidas contra si
mismo, semillas de vida 1000..; apertura de 4 medias
jugadas al azar por partida para diversificar. Aprendizaje
tras cada generacion: regresion ridge en formula cerrada
(sin gradientes) de rasgos de cada posicion vivida hacia el
resultado final (+1/0/-1 negro), acumulando todas las
partidas propias hasta ahi. Nadie le dice valores: salen
de sus resultados.

Retenido_ood sellado: partidas con semillas 9000.. nunca
vividas, apertura aleatoria de 4 medias jugadas, colores
alternados, 30 partidas por enfrentamiento, identico entre
brazos: (A) aprendiz final contra mover aleatorio legal;
(B) aprendiz final contra control_revuelto (sus 8 pesos
permutados por rotacion fija declarada, mismos bytes);
(C) aprendiz final contra base clasica voraz dada
(piedras+territorio+prisioneros, sin aprender);
(D) gen0 (pesos cero) contra aleatorio; constante: mover
siempre la primera legal en orden fijo contra aleatorio,
como suelo. Presupuesto de bytes a igual coste: artefacto
que viaja = 8 pesos float16 = 16 bytes, igual en aprendiz
y revuelto. metrica_secundaria: puntuacion contra base
clasica (fuerza honesta) y pesos aprendidos; umbral de
metrica secundaria declarado: puntuacion contra base
>= 35% para hablar de fuerza util. Umbral_numerico en
cada clausula de la puerta.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, en sellado:
1. aprendiz contra aleatorio >= 70% de puntuacion.
2. aprendiz contra control_revuelto >= 60%.
3. mejora sobre gen0 contra aleatorio >= 15 puntos.
4. legalidad 100% (ninguna jugada ilegal en vida ni
   sellado) y determinismo identico al repetir el sellado.
5. I = (puntuacion contra revuelto - 50)/bytes x 1000 y
   metrica secundaria declarados.
PARCIAL si cruzan 1 y 3. NEGATIVO en otro caso. Veredicto
honesto (veredicto). Riesgos: forma de rasgos dada, valores
descubiertos; tablero 7x7 no 19x19; voraz a 1 jugada sin
busqueda ni lectura de vida/muerte; puntuacion al tope con
fronteras abiertas; fuerza contra humanos o motores no
demostrada. Siguiente pieza sin encolar: busqueda/rollouts
con la evaluacion aprendida y escalar a 9x9.
