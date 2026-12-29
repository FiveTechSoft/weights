# Lateral dificultad maxima (2026-12-29)

Antonio el 2026-12-29 11:07 CET: «Busca mas dificultad, mas
estructuracion, asimila toda la inteligencia que puedas».
Dificultades que quedan medidas como muro: forma no
catalogada (el catalogo de familias sigue dado), excepciones
a la ley, composicion abierta y vocabulario real. Pregunta:
puede un aprendiz inventar la forma desde los residuos (no
elegirla de un catalogo), anotar las excepciones que vive,
componer en abierto a profundidad nunca vivida y hacerlo
sobre palabras reales?

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas por
escenario. Parada declarada: no se ajustan semillas, leyes,
gramatica ni umbrales tras ver resultados; veredicto honesto.
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Mundo y brazos (declarado antes)

Vocabulario real: 120 palabras espanolas; cada palabra atada
a un codigo oculto en 0..12, permutado por semilla (el
significado no ayuda, declarado). El aprendiz ata palabra a
codigo viviendo sondas de una palabra, y despues vive 800
experiencias (a,b,z) -> y entero, z en {0,1}. Leyes
verdaderas por escenario, no dichas al aprendiz y fuera del
catalogo anterior (lineal/producto/anillo/estrella/espejo):
L1 y = xa + 2*xb + 3*min(xa,xb) + z*xa*xb;
L2 y = 2*xa + xb + 4*I(xa>xb) + z*xb^2 - min(xa,xb).
Excepciones: 1,5% de los pares (a,b) llevan un delta fijo
propio que rompe la ley en cualquier z; solo se pueden
aprender si se viven. Composicion abierta: preguntas de
profundidad 2 y 3 aplicando la relacion a resultados de la
relacion, nunca vividas en la vida (solo profundidad 1).
retenido_ood: 2000 preguntas nivel 1 nunca vividas, 1000 de
profundidad 2 y 1000 de profundidad 3, identicas entre
brazos por semilla; mas re-pregunta sellada de pares
excepcion vividos con z nuevo.

Brazos: (A) catalogo anterior: regresion exacta solo con
rasgos del catalogo ya usado (1, xa, xb, z, xa*xb, xa*z,
xb*z); (B) inventor desde residuos: gramatica de primitivas
declarada (1, xa, xb, z, productos, cuadrados, min, max,
|xa-xb|, I(xa>xb), I(xa<xb), y productos con z) de la que
genera rasgos candidatos y busca el subconjunto disperso
(<=5 rasgos) que explica la vida con mas exactos tras
redondeo, reajusta sobre los exactos y anota como excepcion
todo par vivido con residuo no nulo; la forma exacta no esta
en ningun catalogo, se compone desde primitivas mirando
residuos; (C) control_revuelto: codigos permutados, mismos
bytes, misma formula descubierta; (D) tabla que memoriza la
vida; constante: clase fija. controles todos declarados.
Presupuesto de bytes a igual coste: artefacto que viaja =
codigos 4 bits/palabra (60 B) + formula (3 B por rasgo) +
tabla de excepciones vividas (3 B por excepcion), igual en
B y en control_revuelto. metrica_secundaria: I =
(retenido_ood% - control_revuelto%)/bytes x 1000 y alcance
= preguntas deducibles (nivel 1: 120^2 x 2; profundidad 2 y
3 combinatorias declaradas) / bytes; umbral de metrica
secundaria declarado: I y alcance/byte reportados por
escenario. Umbral_numerico en cada clausula de la puerta.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas en L1 y L2:
1. muro del catalogo: brazo A retenido_ood nivel 1 <= 70%.
2. forma inventada: brazo B retenido_ood nivel 1 >= 95%
   (el techo es ~98,5% por excepciones nunca vividas) y
   la forma inventada es funcionalmente equivalente a la
   verdadera en toda la rejilla de codigos en >= 80% de
   semillas (min tambien se escribe con |xa-xb|; equivalencia,
   no identidad de rasgos).
3. excepciones: re-pregunta sellada de pares excepcion
   vividos, z nuevo, >= 90% exacto en brazo B.
4. composicion abierta: brazo B profundidad 2 >= 95% y
   profundidad 3 >= 90%, nunca vividas.
5. control_revuelto, tabla y constante <= 20% nivel 1;
   I y alcance/byte declarados por escenario.
PARCIAL si cruzan 2 y 5. NEGATIVO en otro caso. Veredicto
honesto (veredicto). Riesgos: primitivas de la gramatica
declaradas por nosotros (inventa la forma, no las
primitivas); codigos atados por sondas, no desde texto;
vocabulario real pero significado permutado; mundo cerrado
de 120 palabras, no espanol abierto. Siguiente pieza sin
encolar: primitivas tambien descubiertas y codigos desde
frases reales.
