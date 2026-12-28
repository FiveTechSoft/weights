# Lateral modelo algo mayor: tres puertas + vectores offset a escala (2026-12-28)

Antonio el 2026-12-28 10:07 CET: "Lo probamos en un modelo algo
mayor ?" Se refiere al artefacto de tres puertas + vectores de
fase dim2 con lectura coseno y offset por contexto, POSITIVO 4/4
en 48 símbolos / 2 contextos / nivel 2 (99,90% nivel 2, 100,0%
nivel 1, 225 B, preservado en main daceed0). Esta lateral escala
un paso medido manteniendo el método exacto: mundo
alias+contexto, herencia congelada validada con rollback,
composición heredada, vectores fase dim2 + coseno con offset
por contexto. Pregunta: ¿aguanta al crecer, y cuánta vida
cuesta?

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
una corrida de 4 brazos x 10 semillas y repetición de
determinismo del brazo principal.

## Escala declarada

Brazo principal (el de la puerta): 96 símbolos (12 valores x 8
alias), 4 contextos z=0..3 con coeficiente (1+z) como antes
generalizado, niveles 1-3. Ley no dada al artefacto: nivel 1
clase = (v[x] + (1+z)*v[y]) mod 12; nivel 2 compone dos nivel 1
como A + 2B mod 12; nivel 3 compone dos nivel 2 como C + 2D
mod 12. Vida del padre 4800 experiencias por nivel (50 por
símbolo; el modelo de 48 vivió 1200 = 25 por símbolo, pero al
duplicar símbolos y contextos la densidad de contextos
compartidos que alimenta el descubrimiento de fase cae, así
que la vida principal se escala x4 para mantener esa densidad;
la curva de vida de abajo mide si hacía falta). Ruido 5%.
Deriva de nombres en el heredero: 32 símbolos permutados.
Sonda del heredero 2400 (1800 asignar / 600 validar), sin sonda
nivel 2 ni 3 en el heredero. retenido_ood: nivel 1 parejas
nunca vividas (1/4 de parejas apartadas) x 4 contextos; nivel 2
y nivel 3, 2000 prompts nunca vividos por semilla y nivel.
Azar 8,3%. Semillas 0..9, medias. Interrogatorio semilla 7.

Brazos secundarios de escala/vida (metrica_secundaria, no
puerta, mismos umbrales reportados para ver dónde rompe):
- vida_media_96: 96 símbolos, vida 2400/nivel, sonda 1200
  (900/300), deriva 32.
- vida_misma_96: 96 símbolos, vida 1200/nivel y sonda 600
  (450/150), la misma vida absoluta que el modelo de 48,
  deriva 32.
- estiramiento_192: 192 símbolos (12 valores x 16 alias), 4
  contextos, nivel 3, vida 14400/nivel (75 por símbolo), sonda
  4800 (3600/1200), deriva 64.

## Artefacto declarado (mismo método, generalizado)

Descubrimiento de fase idéntico en algoritmo al intento 3:
diferencias de clase mayoritarias ante contextos compartidos
(como x ante (y,z) compartido; como y solo z=0) +
sincronización de fase, sin backprop, sin ley. Viaja E dim2
[cos theta, sin theta] int8 con una escala. Lectura coseno:
prototipos de clase 12x2 int8, un offset aprendido por
contexto (media circular phi - ángulo de clase en vida nivel 1
del padre, ahora 4 offsets 4x2 int8), rotación
u_x * u_y^(1+z). Composición: tabla nivel 2 12x12 a 4 bits
aprendida de la vida nivel 2 del padre sobre clases nivel 1
predichas, y tabla nivel 3 12x12 a 4 bits aprendida de la vida
nivel 3 del padre sobre clases nivel 2 predichas; ambas
heredadas congeladas, con clase de reserva por nivel si una
pareja no se vivió. Heredero: solo re-etiqueta filas de
embedding (5 barridos, empate conserva fila actual; la
puntuación de candidatas se vectoriza, mismo algoritmo y
mismo desempate que el intento 3) con rollback a identidad si
no mejora en validación; prototipos, offsets y tablas intactos.
Interrogable con prompts texto niveles 1-3; fuera de mundo
rechaza, no alucina.

Bytes que viajan, presupuesto de bytes a igual coste, misma
convención que antes (viaja el artefacto del padre; el
re-etiquetado es adaptación local y no viaja). Principal:
cabecera 16 + E 96x2 int8 y escala (192+4) + prototipos
(24+4) + offsets 4x2 int8 y escala (8+4) + tabla nivel 2 (72)
+ tabla nivel 3 (72) + reservas (2) = 398 B. Estiramiento 192:
16 + (384+4) + 28 + 12 + 72 + 72 + 2 = 590 B. Comparador
tabla/plano analítico: tabla plana nivel 1 principal
96x96x4 entradas a 4 bits = 18432 B; plana nivel 3,
(96x96x4)^2 prompts, inviable; en retenido nunca visto una
tabla memorizada responde la clase de reserva, es decir el
brazo constante. Supervivencia energía 20/+1/-3 sobre el
retenido nivel 3, dolores por 100, metrica secundaria.

Brazos por escala: candidato; herencia ciega (filas sin
re-etiquetar); ablación vectores apagados (E cero); ablación
vectores barajados (filas del heredero permutadas semilla
50000+semilla, control_revuelto); códigos solos comparador
(elaborate por intercambiabilidad + remap + tablas nivel 2/3,
generalizado a 4 contextos, bytes con bits por código según
número de códigos); constante. Controles completos: si los
vectores son decorativos a esta escala, apagarlos o
barajarlos no debe doler. Diagnóstico de rotura declarado:
fracción de símbolos alcanzados por el grafo de diferencias
de fase y aristas del grafo, por brazo de vida.

## Puerta (declarada antes, no se mueve; brazo principal 96)

POSITIVO si todo, umbral_numerico en cada cláusula, medias 10
semillas salvo rechazo:
1. Heredero retenido_ood nivel 3 >= 85%, nivel 2 >= 85% y
   nivel 1 >= 90%.
2. Heredero >= herencia ciega + 20 puntos nivel 3; dolores
   <= 15/100; supervivencia >= 90% sin cobrarla.
3. Vectores pagan: barajados <= 25% y apagados <= 25% nivel 3,
   y candidato >= códigos solos - 5 puntos nivel 3.
4. Bytes <= 1536; constante <= 25%; rechazo fuera de mundo 100%.
PARCIAL si nivel 3 >= 70% con rechazo 100% y barajados <= 25%.
NEGATIVO en otro caso. Veredicto honesto (veredicto); parada
declarada (parada): no se ajustan semillas, vidas, sonda,
deriva, ruido, dim ni umbrales tras ver resultados; el brazo
principal se repite una vez para verificar determinismo y
cifras idénticas salvo cpu_seconds. Riesgos: orden circular de
las etiquetas de clase usado en descubrimiento y prototipos,
forma factorizada y rotación dadas, composición por tablas no
vectorial, deriva de nombres no de ley, alias exactos, vector
de fase como código suave circular en mundo hecho a su medida,
tres peldaños no son lenguaje, supervivencia derivada, vida
principal escalada x4 declarada y medida en la curva.
Siguiente pieza sin encolar según dónde rompa: deriva de la
ley, prototipos sin orden de etiqueta dado, mundo texto con
vectores heredados, o descubrimiento de fase con grafo ralo.
