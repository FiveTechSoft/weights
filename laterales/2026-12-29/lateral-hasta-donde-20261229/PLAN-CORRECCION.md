# Correccion hasta donde: escalar mas lejos (2026-12-29)

Retorno y correccion desde el ultimo positivo. Principal
PARCIAL honesto: clausulas 1,3,4,5,6,7 cumplen (simbolos hasta
384, contextos Z=8, niveles L=5, herencia 75%, adaptabilidad,
saturacion, todo 100% retenido_ood), pero la clausula 2 no
cruza: con vida fija 2400 en S=384 el retenido_ood sigue en
100%, no cae 30 puntos. La organizacion aguanta mas de lo
declarado; el limite de vida esta mas lejos. Una sola cosa
cambia: la escala. Se escala mas lejos hasta localizar la
ruptura, con esta puerta nueva declarada antes de medir, sin
mover la puerta principal ni su veredicto PARCIAL.

Definicion I = (retenido_ood% - control_revuelto%) / bytes
x 1000. Fuera de la cadena, sin tocar la cadena, ronda 187
intacta, sin commit ni push (sin_push), nada encolado
(nada_encolado), repo weights intacto, sin tocar roadmap,
tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' sobre este plan antes de medir,
mas server_info y round_status de solo lectura. Checkpoint:
results-correccion.json. Presupuesto CPU minutos: 3 semillas
en brazos grandes, 5 en dosis y niveles. Parada declarada: no
se ajustan semillas, vida, ruido, bytes ni umbrales tras ver
resultados; veredicto honesto si no cruza.

## Brazos de la correccion

Mismo mundo y controles que el principal: ley
clase = (v[x] + k[z]*v[y]) mod m, ruido 2%, alias barajados,
parejas retenido_ood 25% apartadas, valores descubiertos por
descenso por coordenadas 3 reinicios, control_revuelto mismos
bytes, constante clase de reserva, rechazo fuera de mundo.
Presupuesto de bytes a igual coste dentro de cada brazo:
bytes que viajan contados, bytes = ceil(S*bits/8) + Z + 4,
bits = ceil(log2(m)), control revuelto con los mismos bytes.
metrica_secundaria: alcance S^2*Z y alcance por byte; dolores
por 100 y supervivencia energia 20/+1/-3; umbral
metrica_secundaria reportado: supervivencia >= 90% y dolores
<= 15/100 se anotan sin puerta. Riesgos: los del principal,
mas coste CPU creciente con S y posible optimo local del
descenso a gran escala, que se reporta como limite del
descubridor, no de la organizacion, si aparece.

A. Simbolos mas lejos: S=768 (alias 64) y S=1536 (alias 128),
   m=12, Z=4, vida proporcional 50/simbolo y fija 2400.
B. Dosis de vida en S=384: vida total 300, 600, 1200, 2400
   (0,78 a 6,25 experiencias por simbolo), Z=4.
C. Ley mas rica: m=24 y m=48 clases, alias 4 (S=96 y 192),
   Z=4, k=[1,2,3,4], vida proporcional 50/simbolo. Azar
   100/m.
D. Niveles mas profundos: S=96, Z=4, L=6,7,8 (64, 128 y 256
   simbolos por pregunta), composicion recursiva coeficiente
   aprendido con 600 experiencias nivel 2, control sin
   composicion primera pareja, 400 preguntas retenido_ood.

## Puerta de correccion (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula, medias de
semillas salvo rechazo:
1. S=768 y S=1536 vida proporcional retenido_ood >= 90%,
   control_revuelto <= azar+15, constante <= azar+15,
   rechazo 100%.
2. Ruptura localizada: vida fija 2400 en S=1536 cae al menos
   30 puntos frente a vida proporcional en S=1536.
3. Curva de dosis S=384: vida 300 retenido_ood <= 50% y vida
   2400 >= 90% (el limite es vida por simbolo).
4. Ley rica m=24 y m=48 retenido_ood >= 90% vida proporcional.
5. Nivel L=8 retenido_ood >= 90% y sin composicion <= 40%.
PARCIAL si clausulas 1 y 4 cumplen y alguna de 2,3,5 no.
NEGATIVO en otro caso. Veredicto honesto (veredicto) de la
correccion separado del principal PARCIAL. Riesgos: ver
arriba; escalar esta familia no equivale a escalar un LLM
real, extrapolar es hipotesis; I por byte cae con S aunque el
alcance crece, se reportan ambas. Siguiente pieza sin
encolar: descubrir la forma sin familia dada a gran escala,
o ancla minima herencia 100%, si la cadena elige.
