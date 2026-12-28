# Lateral interrogar nano (2026-12-28), puerta declarada antes de medir

Antonio el 2026-12-28 07:58 CET: entiende que ahora sí hemos creado un
LLM real; úsalo de forma tradicional, muéstrame cómo interrogarlo y
qué obtienes. Honestidad: nano artefacto de mundo con ley, no LLM
general. Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit ni push, nada_encolado, repo weights intacto,
sin tocar tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con validate_plan
kind='lateral' antes de medir. Checkpoint: results.json.

## Artefacto y mundo (declarados)

Tres puertas: mundo alias+contexto (48 símbolos s0..s47, valor oculto
Z12, 4 alias por valor, contexto z en {0,1}, clase nivel 1
a=(v(x)+(1+z)*v(y)) mod 12, ley no dada al artefacto), herencia
congelada validada con rollback (tablas intocables, solo re-etiqueta
mapa nombre->código con sonda 600, validación retenida, rollback
byte-exacto si empeora), composición nivel 2 heredada
((x,y,z1),(u,w,z2)) -> (a+2b) mod 12 sin sonda de nivel 2 en el
heredero. Padre vida 1200+1200 ruido 5%, semilla fija 7 declarada.
Deriva heredero: 16 símbolos permutan valores (nombres, no ley).
retenido_ood nivel 1: parejas nunca vividas x2 contextos.
retenido_ood nivel 2: 2000 cuádruplas nunca vividas. Azar 8,3%.
Bytes que viajan <= 4096. Supervivencia derivada energía 20/+1/-3,
dolores por 100, metrica secundaria.

## Interrogatorio tradicional (declarado)

Prompts texto -> respuesta: nivel 1 OOD, nivel 2 OOD compuesto,
mismo prompt padre vs heredero tras deriva (herencia ciega vs
re-etiquetado), y prompts fuera de su mundo (palabras españolas,
aritmética, símbolo desconocido s99, pregunta abierta): el artefacto
debe rechazar, no alucinar. Transcripción exacta en INFORME.md.
Controles: constante, orden barajado, pieza apagada = base tabla
concreta cifra a cifra, estructura dada como techo.
Brazos: base tabla concreta, herencia ciega, candidato, constante.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula:
1. Heredero nivel 2 retenido_ood >= 85% y nivel 1 >= 90%.
2. Heredero >= herencia ciega + 20 puntos nivel 2; dolores <= 15/100;
   supervivencia >= 90% sin cobrarla.
3. Fuera de mundo: rechazo 100% de prompts ajenos, cero alucinación.
4. Bytes <= 4096; constante <= 25%; orden barajado <= 25%;
   pieza apagada exacta; estructura dada >= 90%.
PARCIAL si nivel 2 >= 70% con rechazo 100% y controles en verde.
NEGATIVO en otro caso. Veredicto honesto (veredicto); parada
declarada (parada): no se ajustan semilla, vidas, sonda, deriva,
ruido ni umbrales tras ver resultados. Presupuesto CPU segundos.
Riesgos: deriva de nombres no de ley, alias exactos, forma
factorizada dada, dos peldaños no son lenguaje, supervivencia
derivada. Siguiente pieza sin encolar: deriva de la ley.
