# Lateral C vs nuestro modelo, escala comun (2026-12-29)

Antonio el 2026-12-29 10:19 CET: «Compara la inteligencia del
lenguaje c con nuestro modelo» y «Comparalos en una escala
comun». Escala comun declarada, la misma de hoy: **I =
(retenido_ood% - control_revuelto%) / bytes que viajan x 1000**,
mas alcance = combinaciones deducibles / bytes que viajan.
Nuestro modelo: geometria compleja 139 nodos ya medida hoy
(lateral-geometria-compleja-20261229/results.json, POSITIVO
5/5: receta 16 bytes, retenido_ood 100%, control_revuelto
45.77%, I=3389.4, alcance 16926 frases, 1057.9
combinaciones/byte); se recuentan sus cifras desde ese
results.json, no se re-mide. Brazo C nuevo: subconjunto
declarado de C (tipos int/double/char, operadores
+ - * / %, comparaciones, asignacion, return, if, for) con
programas sellados nunca enumerados; el juez/interprete de la
receta C-mini predice validez y salida, y el oraculo es gcc
real (-std=c11 -Werror, compilar y ejecutar). Retorno y
correccion: si una clausula no cruza, volver al ultimo
positivo, cambiar una cosa con puerta nueva declarada antes en
PLAN-CORRECCION.md y repetir sin mover esta puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas juicio,
determinismo repetido en la parte sin gcc. Parada declarada:
no se ajustan semillas, subconjunto, programas ni umbrales
tras ver resultados; veredicto honesto. Riesgos declarados
abajo.

## Brazos y contabilidad (declarado antes)

- receta C-mini: artefacto de bytes que viajan = codificacion
  compacta declarada en experiment.py de tipos, operadores,
  compatibilidades y plantillas de control del subconjunto;
  su longitud exacta se cuenta en el informe. Juzga validez
  (tipos/asignacion/return/% solo enteros) y predice la
  salida de programas con for/if/acumulador.
- control_revuelto: misma receta y bytes, significados de
  operadores permutados (+ por *, % por /) y compatibilidad
  de tipos permutada: la gramatica apunta mal.
- tabla memorizada: solo acierta programas vividos exactos
  (conjunto vivido declarado, disjunto del sellado).
- constante: acepta siempre / predice siempre el mismo valor.
- metrica_secundaria: contabilidad de sistema completo.
  Para C, bytes del compilador gcc instalado (directorio
  /usr/lib/gcc) como artefacto que viaja si se cuenta el
  sistema entero; para nuestro modelo, aprendiz+lexico ya
  declarado. Umbral de metrica secundaria declarado: se
  reporta para ambos con bytes > 0 y sin umbral de cruce,
  no entra en la puerta:
  la escala comun principal es receta contra receta, y se
  declara que los mundos son distintos (C deduce programas
  reales de un subconjunto de un lenguaje real; nuestro
  modelo deduce frases de un mundo geometrico miniatura).
  Alcance C: programas distintos de la familia declarada
  (juicio + prediccion) contados combinatoriamente en el
  informe; alcance de C completo no acotado, declarado.

Tareas selladas identicas entre brazos por semilla: juicio
600 (300 programas validos + 300 con una violacion, verdad
por gcc -fsyntax-only -Werror) y prediccion 300 (salida de
programas compilados y ejecutados con gcc), retenido_ood
media de juicio y prediccion. Presupuesto de bytes a igual
coste: receta y revuelto declaran los mismos bytes; tabla
declara sus programas exactos. Umbral_numerico en cada
clausula de la puerta.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas:
1. receta C-mini: retenido_ood >= 90% (juicio y prediccion
   por separado >= 85%) contra oraculo gcc.
2. control_revuelto, tabla y constante <= 65% de
   retenido_ood; I de la receta C > 0.
3. cifras de nuestro modelo recuentadas desde su
   results.json identicas a las citadas (16 bytes, 100%,
   45.77%, I=3389.4, alcance 16926).
4. tabla comparativa en escala comun (I y alcance/byte,
   receta contra receta) y contabilidad secundaria de
   sistema completo declarada para ambos.
5. solape 0 entre programas vividos y sellados.
PARCIAL si solo cruza la clausula 1. NEGATIVO en otro caso.
Veredicto honesto (veredicto). Riesgos: el subconjunto C y
su receta se dan (forma dada, como en nuestro modelo); gcc
es oraculo externo real, no nuestro aprendiz; mundos
distintos y alcances no homogeneos (frases geometricas
contra programas); contar solo la receta minima favorece a
ambos por igual pero oculta el sistema completo, por eso la
contabilidad secundaria. Siguiente pieza sin encolar:
descubrir la gramatica C desde programas vividos sin darla,
si la cadena elige.
