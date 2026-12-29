# Lateral puente arreglo: coherencia con vida fija (2026-12-29)

Antonio el 2026-12-29 09:54 CET: «¿puedes arreglarlo?».
El puente grande colapsa con vida fija: 600 acciones y 39
frases de categoría dan retenido_ood 25,0% a 800 palabras
(25,63% a 200), frente a 95,74% con vida proporcional.
Arreglo sin más vida total: compartir símbolo
raíz/calificativo, herencia de categoría por firma de
verbos y muestreo activo de raíces menos vistas.
Definición operativa: **I = (retenido_ood% −
control_revuelto%) / bytes que viajan × 1000**.
Retorno y corrección: si una cláusula no cruza, volver al
último positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, más server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas por
escala y brazo, determinismo repetido. Parada declarada:
no se ajustan semillas, vocabulario, ley, tareas ni
umbrales tras ver resultados; veredicto honesto. Riesgos
declarados abajo.

## Diagnóstico del colapso (declarado antes)

Con vida fija solo 39 expresiones exactas tienen símbolo
atado («llave», no «llave roja») y la compatibilidad de
cada verbo solo se aprende si las tres palabras de la
acción ya son conocidas: a 800 casi ninguna acción enseña
nada y casi ninguna frase nueva se puede componer ni
juzgar. No falta vida en total (639 frases); falta
organización para aprovecharla: cada acción contiene tres
palabras y un verbo, y eso ya es información de categoría.

## Brazos, misma vida total en todos

Vida idéntica por brazo y escala: 600 acciones + 39 frases
de categoría = 639 frases vividas, ni una más. Escalas 200
y 800 palabras, misma ley, vocabulario y tareas selladas
del puente grande; miembro retenido de cada categoría
fuera de las acciones en todas sus variantes (más estricto
que el original a 800). Tareas idénticas entre brazos por
semilla: generación 300 (intención con objeto y lugar
retenidos, frase nunca vivida), juicio 300 lícitas + 300
con una violación, retenido_ood media de generación y
juicio. metrica_secundaria: rechazo fuera de mundo 100
frases con palabras desconocidas y comprensión 200 frases
nuevas; umbral de metrica secundaria declarado en la
cláusula 3 de la puerta.

brazos:
- base_fija: el diseño original. Conoce solo las 39
  expresiones exactas de las frases de categoría;
  compatibilidad solo si las tres palabras son conocidas.
- raiz: compartir símbolo raíz/calificativo («llave roja»
  hereda el símbolo de «llave» si la raíz está anclada) y
  compatibilidad por hueco: una acción enseña qué admite
  el verbo en cada hueco cuya raíz esté anclada, sin
  exigir conocer las otras dos palabras.
- herencia: raiz más herencia de categoría por firma. Cada
  raíz acumula, de las mismas 600 acciones pasivas, con
  qué verbos aparece en su hueco; las 39 raíces ancladas
  (unas 3 por categoría) dan el prototipo de firma de
  cada categoría con suavizado 0,5; cada raíz no anclada
  se clasifica en la categoría de su hueco cuya firma
  mejor explica sus verbos. Raíz nunca vista: desconocida.
  La compatibilidad se completa con las raíces ya
  clasificadas. Sin etiquetas nuevas: solo las 39 frases
  de categoría y las acciones ya vividas.
- arreglo_activo: herencia más muestreo activo. El
  aprendiz elige en cada acción las raíces menos vistas
  de cada hueco (rotación con pasos coprimos para variar
  las parejas) y el mundo responde con una frase lícita
  con esas tres raíces, verbo uniforme entre los lícitos
  para la terna. Mismo total: 600 acciones. La información
  es la frase respuesta, como en pasivo; cambia quién
  elige las palabras, no cuántas frases se viven.
- controles: control_revuelto, mismos bytes con las
  categorías de raíz permutadas dentro de cada hueco y la
  misma compatibilidad del arreglo; tabla memorizada de
  frases exactas; constante.

Presupuesto de bytes a igual coste: bytes que viajan del
arreglo: categorías por raíz presente a 5 bits (categoría
y género), no por expresión, más matrices de
compatibilidad y gramática declaradas (37 B como en el
puente); el léxico compartido se reporta aparte y no entra
en I. La base usa la fórmula original por expresión.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula, medias
de 10 semillas:
1. arreglo_activo con vida fija: retenido_ood >= 90% en
   800 y en 200 (generación y juicio por separado >= 85%
   en ambas escalas).
2. control_revuelto y tabla <= 65% en 200 y 800; I > 0
   en ambas escalas.
3. rechazo fuera de mundo >= 95% en 200 y 800.
4. misma vida verificada: 600 acciones y 39 frases de
   categoría en todos los brazos, y el arreglo supera a
   base_fija en 800 por >= 50 puntos de retenido_ood.
PARCIAL si herencia pasiva cruza la cláusula 1 pero el
muestreo activo no, o si arreglo_activo llega a >= 75% en
800 sin cruzar el 90%. NEGATIVO en otro caso.
Determinismo repetido cifras idénticas salvo cpu_seconds.
Veredicto honesto (veredicto). Riesgos: plantillas,
categorías con nombre, calificativos y morfología dados
(forma dada); valores y compatibilidades descubiertos;
las 800 son expresiones de 192 raíces con calificativos,
no 800 raíces independientes; el muestreo activo supone
que el mundo responde frases lícitas a las palabras que el
aprendiz pide, y el verbo respuesta puede confundir la
firma según las raíces acompañantes; mundo cerrado, no
español abierto ni LLM real; sin gradiente, sí experiencia
contada. Siguiente pieza sin encolar: raíces
independientes a gran escala y categorías sin nombre, si
la cadena elige.
