# Correccion lateral ajedrez inteligencia (2026-12-29)

Principal PARCIAL honesto, puerta de PLAN.md sin mover:
aprendiz legal 99,60% y lejos 99,51%, pero composicion
captura 80,66%, jaque 79,36%, mate 58,00% (clausula 2 no
cruza). Causa medida: patrones con destino enemigo
hambrientos en la vida -capturar es raro al azar-, aunque
el mismo patron con destino vacio si se vivio; jaque y mate
preguntan justo por ataque a destino enemigo.

Retorno al ultimo positivo (legal/lejos y controles) y una
sola cosa cambia: compartir el patron entre ocupaciones
vacio/enemigo salvo contradiccion vivida -desplazamiento
legal en una ocupacion e ilegal en la otra con camino libre,
como el peon: adelante solo vacio, diagonal solo enemigo-.
Misma vida 4000, mismas semillas, mismo sellado, mismos
brazos control_revuelto, constante y tabla, sin_tocar_cadena,
ronda 187 intacta, sin_push, nada_encolado, mcp
validate_plan kind='lateral' antes de medir la correccion,
checkpoint results.json, presupuesto CPU segundos, parada
sin ajustar umbrales, veredicto honesto, riesgos y
metrica_secundaria como en PLAN.md, retenido_ood identico,
bytes recalculados con la misma codificacion 14 bits por
patron tras compartir, umbral_numerico sin mover.

## Puerta correccion (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas, mismos umbrales:
1. aprendiz retenido_ood legal >= 90% y lejos >= 90%.
2. composicion: jaque >= 90%, captura >= 90%, mate >= 90%.
3. control_revuelto <= 70%, tabla <= 70%, constante <= 55%.
4. receta dada >= 99% legal.
5. I y alcance/byte declarados, alcance/byte > 100.
PARCIAL si cruzan 1 y 3. NEGATIVO en otro caso.

Presupuesto de bytes a igual coste declarado. Sin commit ni
push por el agente lateral: sin_push. Nada encolado a la
cadena; la cadena elige: nada_encolado. Sin tocar la ronda
en curso ni la cadena: sin_tocar_cadena. Umbral de
metrica_secundaria declarado: alcance/byte mayor que 100.
Metrica secundaria: alcance por byte, umbral declarado
mayor que 100.
