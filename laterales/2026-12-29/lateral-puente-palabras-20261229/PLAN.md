# Lateral puente de palabras con sentido (2026-12-29)

Antonio el 2026-12-29 08:55 CET: organizar como experimento
el puente que falta para usar la inteligencia medida con
palabras y frases con sentido, sin entrenamiento por
gradiente y con nuestra forma: elaborar símbolos desde la
experiencia, componer con gramática y verificar sellado.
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
results.json. Presupuesto CPU segundos: 10 semillas,
determinismo repetido. Parada declarada: no se ajustan
semillas, vocabulario, ley, tareas ni umbrales tras ver
resultados; veredicto honesto. Riesgos declarados abajo.

## Puente declarado

Vocabulario español real atado a símbolos por frases de
experiencia, no por entrenamiento por gradiente: el aprendiz
solo cuenta y elabora. Forma dada y declarada: tres
plantillas («X es una persona / un animal», «X es de papel /
de metal / comida / bebida / de la naturaleza», «X es un
contenedor / un hogar / un lugar de lectura / un lugar al
aire libre / un mueble») y la plantilla de acción «La niña
pequeña guarda la llave en la caja» con concordancia de
género y número. Valores descubiertos: qué palabra lleva
qué símbolo, qué género lleva cada nombre y qué categorías
admite cada verbo, solo de las frases vividas.

Mundo con ley, vocabulario cerrado y declarado: 8 sujetos
(niña, niño, abuela, abuelo, maestra, maestro, perra,
perro), 4 adjetivos con género (pequeño/a, tranquilo/a,
curioso/a, cansado/a), 6 verbos (guarda, busca, mira, lee,
come, bebe), 18 objetos (llave, moneda, carta, libro,
revista, mapa, manzana, pera, pan, queso, sopa, leche,
zumo, limonada, luna, flor, pájaro, árbol) y 12 lugares (caja,
mochila, cajón, casa, cocina, biblioteca, librería, jardín,
parque, plaza, mesa, escritorio). Ley oculta al aprendiz:
leer solo personas y objetos de papel; comer solo comida;
beber solo bebida (la sopa lleva ambos símbolos); guardar
papel, metal o comida en contenedor u hogar; buscar y mirar
cualquier categoría conocida; cada verbo admite solo ciertas
categorías de lugar. Experiencias por semilla: 39 frases de
categoría y 600 frases de acción lícitas, con pares
verbo-objeto y verbo-lugar retenidos a propósito (un miembro
de cada categoría admitida nunca aparece con ese verbo):
generalizar exige el símbolo, no la pareja memorizada.

Brazos, mismo aprendiz y mismas tareas selladas:
- candidato: símbolos elaborados + gramática compone.
- control_revuelto (barajado): mismos bytes, ataduras
  palabra-símbolo permutadas dentro de cada hueco.
- tabla: memoriza frases exactas vividas, sin símbolos.
- constante: siempre «la llave en la caja» / siempre sí.
- frecuencia: objeto y lugar más frecuentes por verbo,
  pareja memorizada sin categoría.

Tareas selladas retenido_ood, frases nuevas nunca vividas:
- generación: dada intención (sujeto, verbo, categoría de
  objeto, categoría de lugar), componer frase española
  completa; acierta si es lícita según la ley, la frase
  exacta no se vivió y los pares verbo-objeto y verbo-lugar
  son de los retenidos. 300 por semilla.
- juicio: 300 frases nuevas con sentido y 300 con una
  violación (categoría de objeto, de lugar, de sujeto o
  concordancia); acierto equilibrado.
retenido_ood es la media de generación y juicio.
metrica_secundaria: comprensión de frase nueva (¿quién?,
¿qué hace?, ¿qué?, ¿dónde?, 200 frases) y rechazo fuera de
mundo (100 frases con palabras desconocidas, p. ej.
astronauta, cohete, Marte); umbral de metrica secundaria
declarado en las cláusulas 3 y 4 de la puerta.

Presupuesto de bytes a igual coste: bytes que viajan del
artefacto candidato: ataduras
palabra-símbolo 50 bytes, matrices de compatibilidad 13 bytes,
géneros 5 bytes, gramática 24 bytes declarados: 92 bytes.
control_revuelto viaja con los mismos 92 bytes. El léxico
español compartido se reporta aparte y no entra en I, como
la receta de la melodía no contaba el piano.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula, medias
de 10 semillas:
1. candidato retenido_ood >= 90% (generación y juicio por
   separado >= 85%).
2. controles control_revuelto, tabla, constante y
   frecuencia: retenido_ood <= 65% cada uno.
3. I > 0 con bytes declarados; comprensión >= 90%.
4. rechazo fuera de mundo >= 95%.
PARCIAL si cláusulas 1 y 4 cumplen. NEGATIVO en otro caso.
Determinismo repetido cifras idénticas salvo cpu_seconds.
Veredicto honesto (veredicto). Riesgos: plantillas,
categorías con nombre y morfología de género/número dadas
(forma dada), valores y compatibilidades descubiertos;
mundo miniatura cerrado, no español abierto ni LLM real;
sin entrenamiento significa sin gradiente, sí hay
experiencia contada y elaborada. Demuestra el puente en
pequeño: palabra atada a símbolo + gramática que compone
frases nuevas con sentido y rechaza lo de fuera. Siguiente
pieza sin encolar: categorías sin nombre, descubiertas solo
por contextos de acción, si la cadena elige.
