# Lateral vectores + tres puertas, intento 3 (2026-12-28)

Antonio el 2026-12-28 08:00 CET: "intentalo" — unir vectores al
artefacto de tres puertas. Intentos 1 y 2 NEGATIVO medidos con
puerta declarada antes (embedding espectral dim8: nivel 1 16,7%,
nivel 2 10,4%; embedding armónico de fase con prototipos ridge
sin offset: nivel 1 57,1%, nivel 2 11,9%; códigos solos 93,0%,
279 B). No se mueven sus puertas ni se ocultan: quedan en
`lateral-vectores-tres-puertas-20261228/`. Diagnóstico post-hoc
declarado antes de este intento: la fase circular descubierta es
exacta (error medio 0,016° en 20 semillas) y con lectura coseno
más un offset aprendido por contexto z el retenido del padre da
100% en 20 semillas; herencia con deriva, nivel 2, bytes y
ablación de esa lectura quedaron sin medir bajo puerta. Eso es
lo que mide este intento 3, con puerta propia declarada antes
de medir y los mismos umbrales de los intentos 1-2.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit ni push, nada_encolado, repo weights
intacto, sin tocar roadmap, MCP del repo,
tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, más server_info y
round_status de solo lectura como trabajo real; fricción o
mejora que el uso revele se anota en INFORME.md sin modificar
el repo. Checkpoint: results.json. Presupuesto CPU segundos:
una corrida de 20 semillas y su repetición de determinismo.

## Artefacto intento 3 declarado

Mismo mundo, vidas, semillas 0..19, deriva 16 nombres, sonda
600 (450 asignar / 150 validar), retenido_ood nivel 1 parejas
nunca vividas x2 contextos y nivel 2 2000 cuádruplas nunca
vividas por semilla, azar 8,3%, interrogatorio semilla 7, como
PLAN.md/PLAN2.md del intento anterior. Padre vida 1200+1200
ruido 5%. Ley no dada al artefacto. Código autocontenido:
descubrimiento de fase y elaborate/remap copiados sin cambiar
el algoritmo de experiment2.py y de la tercera puerta.

Vectores: fase theta por símbolo descubierta igual que el
intento 2 (diferencias de clase mayoritarias ante contextos
compartidos + sincronización de fase, sin backprop). Viaja solo
la primera armónica, que es la que la lectura coseno lee:
E dim2 = [cos theta, sin theta] por símbolo, cuantizado int8
con una escala, evaluado des-cuantizado y normalizado. Cómputo
nivel 1 igual que el intento 2: rotación u_x * u_y^(1+z) con
vectores unidad. Lectura nueva, la del diagnóstico: prototipos
coseno de clase (vector unidad por clase en su ángulo de
etiqueta, 12x2 int8 con una escala) y un offset aprendido por
contexto z (media circular de phi - ángulo de clase en la vida
nivel 1 del padre, por z; vector unidad 2x2 int8 con una
escala). Puntuación de clase c: coseno entre phi rotado por
-offset_z y el prototipo c, todo des-cuantizado y normalizado
antes de puntuar: lo que viaja es lo que se mide. Prototipos y
offsets viajan heredados congelados.

Nivel 2: tabla de composición del artefacto de tres puertas,
aprendida de la vida nivel 2 del padre sobre (clase nivel 1
predicha A, clase nivel 1 predicha B) -> clase mayoritaria,
12x12 entradas a 4 bits, con clase global de reserva si una
pareja no se vivió; heredada congelada, sin sonda nivel 2 en
el heredero. Se declara por qué no se repite la lectura nivel
2 de los intentos 1-2: una lectura lineal aditiva sobre
[pa, pb, 1] es estructuralmente ciega a una composición tipo
a+2b (la esperanza condicional dado solo a, o solo b, es
constante), así que medirla otra vez no mediría la lectura
coseno con offset. Esa lectura aditiva queda como brazo
diagnóstico secundario (ridge lambda=1 sobre softmax de las
puntuaciones coseno, como el intento 2), metrica_secundaria,
no viaja, sus bytes no cuentan y no entra en la puerta; sirve
para atribuir el nivel 2 a la tabla frente a la lectura.

Herencia congelada: el heredero solo re-etiqueta qué fila de
embedding lleva cada nombre (5 barridos puntuando candidatas
en la sonda de asignación contra la lectura congelada, empate
conserva la fila actual), con rollback a filas identidad si no
mejora en validación; prototipos, offsets y tabla no se tocan.
Interrogable con prompts texto; fuera de mundo rechaza, no
alucina. Bytes que viajan <= 1536, presupuesto de bytes a
igual coste: bytes leídos/contados del artefacto cuantizado
completo, con la misma convención de los intentos 1-2 y de
códigos (viaja el artefacto del padre; el re-etiquetado es
adaptación local del heredero con su sonda y no viaja).
Cuenta exacta declarada: cabecera 16 + E 48x2 int8 y escala
(96+4) + prototipos 12x2 int8 y escala (24+4) + offsets 2x2
int8 y escala (4+4) + tabla nivel 2 144 entradas a 4 bits (72)
+ clase de reserva (1) = 225 B en toda semilla. Supervivencia
energía 20/+1/-3, dolores por 100, metrica secundaria.

Brazos: candidato coseno+offset; códigos solos comparador
(elaborate+remap+tabla nivel 2); herencia ciega (filas sin
re-etiquetar); ablación vectores apagados (E cero, resto
congelado); ablación vectores barajados (filas del heredero
permutadas con semilla fija 50000+semilla, control_revuelto);
constante. Controles completos: si los vectores son
decorativos, apagarlos o barajarlos no debe doler.

## Puerta intento 3 (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula, medias 20
semillas salvo rechazo; cláusulas exactas de los intentos 1-2:
1. Heredero nivel 2 retenido_ood >= 85% y nivel 1 >= 90%.
2. Heredero >= herencia ciega + 20 puntos nivel 2; dolores
   <= 15/100; supervivencia >= 90% sin cobrarla.
3. Vectores pagan: barajados <= 25% y apagados <= 25% nivel 2, y
   candidato >= códigos solos - 5 puntos.
4. Bytes <= 1536; constante <= 25%; rechazo fuera de mundo 100%.
PARCIAL si nivel 2 >= 70% con rechazo 100% y barajados <= 25%.
NEGATIVO en otro caso. Veredicto honesto (veredicto); parada
declarada (parada): no se ajustan semillas, vidas, sonda,
deriva, ruido, dim, lambda ni umbrales tras ver resultados del
intento 3; la corrida se repite una vez para verificar
determinismo y cifras idénticas salvo cpu_seconds. Riesgos:
orden circular de las etiquetas de clase usado en el
descubrimiento de fase y en los prototipos (ya usado en el
intento 2), forma factorizada y rotación dadas, la tabla de
composición es del artefacto de tres puertas y no vectorial,
deriva de nombres no de ley, alias exactos, vector de fase
como código suave circular, dos peldaños no son lenguaje,
supervivencia derivada. Siguiente pieza sin encolar: deriva
de la ley, prototipos aprendidos sin orden de etiqueta dado,
y mundo texto con vectores heredados.
