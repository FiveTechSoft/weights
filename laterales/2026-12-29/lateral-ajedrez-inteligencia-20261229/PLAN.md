# Lateral ajedrez inteligencia (2026-12-29)

Antonio el 2026-12-29 10:31 CET: «adquiere la inteligencia
del ajedrez». Pregunta: puede un aprendiz adquirir de
partidas/ejemplos propios la organizacion del ajedrez
miniatura -movimiento, captura, jaque, mate- y deducir
posiciones selladas nunca vividas, en pocos bytes, frente a
memorizar la tabla de lo vivido.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas.
Parada declarada: no se ajustan semillas, reglas ni
umbrales tras ver resultados; veredicto honesto.
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Mundo y brazos (declarado antes)

Ajedrez miniatura declarado: tablero 8x8, piezas blancas
P,N,B,R,Q,K; peon sin doble paso ni enroque ni promocion ni
captura al paso; piezas negras como bloqueos/capturables y
rey negro para jaque/mate; captura del rey prohibida (es
jaque); legalidad pseudo-legal sin seguridad del rey propio
salvo en el mate K+Q contra k. Oraculo de reglas solo para
etiquetar y generar; el aprendiz no lo ve.

Vida del aprendiz: 4000 ejemplos equilibrados legal/ilegal
por semilla, pieza y casilla al azar, 0-3 bloqueos propios y
0-3 enemigos, desplazamiento maximo 3. Representacion dada
(forma): patrones por pieza y ocupacion destino
(vacio/enemigo), paso exacto o rayo extrapolable si se viven
multiplos, bloqueo por piezas intermedias salvo salto tipo
caballo, destino propio nunca legal. Valores descubiertos:
que patrones tiene cada pieza. Jaque y mate nunca se viven
como etiqueta: se componen desde los patrones descubiertos.

Retenido_ood sellado por semilla, identico entre brazos:
2000 preguntas legal/ilegal equilibradas sin restriccion de
distancia (subconjunto lejos: deslizantes a distancia >=4,
nunca vivida), 1000 de jaque equilibradas (el movimiento da
jaque al rey negro), 1000 de captura equilibradas (destino
enemigo), 400 posiciones K+Q contra k equilibradas
mate/no-mate con negras a mover y en jaque.
Brazos: (A) aprendiz de patrones; (B) receta dada, patrones
verdaderos con la misma codificacion; (C) tabla memorizada
de ejemplos vividos exactos, resto ilegal;
(D) control_revuelto: patrones del aprendiz permutados entre
piezas, mismos bytes; constante: siempre ilegal/no.
Presupuesto de bytes a igual coste: artefacto que viaja =
patrones codificados 14 bits por patron (pieza, ocupacion,
desplazamiento base, rayo/paso), igual en A/B/D.
metrica_secundaria: alcance = 6 piezas x 64 x 63 preguntas
base / bytes, y acierto lejos; umbral de metrica secundaria
declarado: alcance/byte mayor que 100.
Umbral_numerico en cada clausula de la puerta.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas:
1. aprendiz retenido_ood legal >= 90% y lejos >= 90%.
2. composicion nunca vivida: jaque >= 90%, captura >= 90%
   y mate >= 90%.
3. control_revuelto <= 70%, tabla <= 70% y constante
   <= 55% en legal sellado.
4. receta dada >= 99% legal (cordura del mundo).
5. I = (retenido_ood% - control_revuelto%)/bytes x 1000 y
   alcance/byte declarados.
PARCIAL si cruzan 1 y 3. NEGATIVO en otro caso. Veredicto
honesto (veredicto). Riesgos: miniatura declarada por
nosotros, forma de representacion dada y valores
descubiertos; ajedrez completo, estrategia y valoracion de
posiciones no demostrados. Siguiente pieza sin encolar:
descubrir tambien la representacion y jugar partidas
completas contra un rival sellado.
