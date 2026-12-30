# Lateral lenguaje abierto pieza 2: primitivas descubiertas (2026-12-30)

Antonio el 2026-12-30 04:46 CET: plan para mejorar el lenguaje
abierto y agentes trabajando en el. Pieza 2 del plan:
primitivas descubiertas desde los residuos de las frases.
La pieza anterior (dificultad maxima, 2026-12-29) inventaba
la forma componiendo primitivas de una gramatica declarada
(min, max, productos, umbrales de comparacion). Muro que
queda: las primitivas mismas las damos nosotros. Pregunta:
puede el aprendiz descubrir la primitiva —una particion
nueva de los codigos, un simbolo nuevo— mirando solo los
residuos de las frases vividas, sin que nadie le nombre
modulo, umbral ni igualdad de grupo?

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas por
escenario. Parada declarada: no se ajustan semillas, leyes,
algoritmo ni umbrales tras ver resultados; veredicto honesto.
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Mundo y brazos (declarado antes)

Vocabulario real: 120 palabras espanolas; cada palabra atada
a un codigo oculto en 0..12, permutado por semilla (el
significado no ayuda, declarado). Frases vividas: 800
experiencias «a con b en contexto z da y», z en {0,1}, tras
atar palabra a codigo con sondas de una palabra. Leyes
verdaderas por escenario, no dichas al aprendiz, construidas
con primitivas que NO estan en la gramatica declarada de la
pieza anterior:
L1 y = xa + 2*xb + 2*z + 6*I(xa mod 3 == xb mod 3)
   (primitiva verdadera: igualdad de clase modulo 3);
L2 y = 2*xa + xb + 3*z + 8*I(xa>=7 y xb>=7) - 4*I(xa<3)
   (primitivas verdaderas: umbrales 7 y 3, conjuncion).
Excepciones: 1,5% de los pares (a,b) llevan un delta fijo
propio que rompe la ley en cualquier z; solo se pueden
aprender si se viven. Composicion: preguntas de profundidad
2 y 3 aplicando la relacion limpia a resultados de la
relacion (codigo intermedio = y mod 13), nunca vividas.
retenido_ood: 2000 preguntas nivel 1 nunca vividas, 1000 de
profundidad 2 y 1000 de profundidad 3, identicas entre
brazos por semilla; mas re-pregunta sellada de pares
excepcion vividos con z nuevo.

Brazos: (A) gramatica declarada anterior: regresion con
subconjunto disperso (<=5) de los rasgos ya usados (1, xa,
xb, z, productos, cuadrados, min, max, |xa-xb|, I(xa>xb),
I(xa<xb), productos con z); ninguna primitiva nueva.
(B) descubridor de primitivas desde residuos: (i) ajusta la
base lineal entera (c0,c1,c2,c3) que mas frases exactas
explica; (ii) matriz de residuos R[xa,xb] = moda del residuo
por celda de codigos; (iii) descubre la primitiva como
particion: agrupa valores de xa con perfiles de residuo
iguales (distancia <= 0,15 entre celdas observadas) y lo
mismo para xb —nadie le dice modulo ni umbral, la particion
sale de que filas/columnas se comportan igual—; (iv) tabla
de bloques B[grupo_fila, grupo_columna] = mediana del
residuo en el bloque; predice base + bloque; (v) anota como
excepcion todo par vivido con residuo final no nulo.
(C) control_revuelto: codigos permutados, mismos bytes,
misma formula descubierta; (D) tabla que memoriza la vida;
constante: clase fija. controles todos declarados.
Presupuesto de bytes a igual coste: artefacto que viaja =
codigos 4 bits/palabra (60 B) + base (4 B) + particiones
(26 etiquetas de 2 bits, 7 B) + tabla de bloques (1 B por
bloque) + tabla de excepciones vividas (3 B por excepcion),
igual formula en B y en control_revuelto. metrica_secundaria:
I = (retenido_ood% - control_revuelto%)/bytes x 1000 y
alcance = preguntas deducibles (nivel 1: 120^2 x 2;
profundidad 2 y 3 combinatorias declaradas) / bytes; umbral
de metrica secundaria declarado: I y alcance/byte reportados
por escenario. Umbral_numerico en cada clausula de la puerta.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas en L1 y L2:
1. muro de la gramatica dada: brazo A retenido_ood nivel 1
   <= 70%.
2. primitiva descubierta: brazo B retenido_ood nivel 1
   >= 95% (techo ~98,5% por excepciones nunca vividas) y
   las particiones descubiertas coinciden con las verdaderas
   salvo renombrar grupos en >= 80% de semillas.
3. excepciones: re-pregunta sellada de pares excepcion
   vividos, z nuevo, >= 90% exacto en brazo B.
4. composicion: brazo B profundidad 2 >= 95% y
   profundidad 3 >= 90%, nunca vividas.
5. control_revuelto, tabla y constante <= 20% nivel 1;
   I y alcance/byte declarados por escenario.
PARCIAL si cruzan 2 y 5. NEGATIVO en otro caso. Veredicto
honesto (veredicto). Riesgos: el aprendiz si recibe los
codigos numericos atados por sondas y la idea generica de
particion por perfiles iguales (descubre que particion, no
que existen particiones); vocabulario real pero significado
permutado; frases plantilla, no espanol abierto; mundo
cerrado de 120 palabras. Siguiente pieza sin encolar:
codigos atados desde frases reales sin sondas y primitivas
sobre rasgos de palabra, no sobre codigos dados.
