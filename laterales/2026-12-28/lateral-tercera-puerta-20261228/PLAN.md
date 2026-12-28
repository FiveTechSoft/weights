# Lateral tercera puerta (2026-12-28), puerta declarada antes de medir

Antonio confirma el 2026-12-28 07:55 CET: ya tenemos dos puertas
—mundo rico alias+contexto POSITIVO y herencia sin destruir POSITIVO
6/6—, dijiste tres, ¿cómo acceder a la tercera? Tercera: composición
de niveles que viaje en pocos bytes. Contexto medido: escalera nivel2
POSITIVO 99,8%/185 B, dos bloques POSITIVO 99,76%/201 B, símbolo cruza
roles PARCIAL por bytes, subespacios anidados NEGATIVO, borrosidad
PARCIAL; mundo nuevo 93,9/6,1/100/207 B; herencia congelada validada
con rollback 96,2/3,8/100/207 B con deriva de nombres. Fuera de la
cadena, sin_tocar_cadena, ronda 187 intacta, sin_push, sin commit ni
push, nada_encolado, repo weights intacto, sin tocar
tests/test_wsplang_model_fails.py ni workflows, data/nanowsp_key.npz
intacto. MCP real del repo (engine/wsplang_mcp_server.py) usado por
stdio con validate_plan kind='lateral' antes de medir. Checkpoint:
results.json.

## Idea: acceder a la tercera sobre las dos ganadas

La escalera ya compuso nivel 2 viviendo en una sola generación; lo no
probado es que la composición viaje: que el heredero, tras deriva de
nombres, componga nivel 2 sobre símbolos heredados sin reescribir los
valores. Acceso propuesto: el padre elabora nivel 1 (códigos por
intercambiabilidad + tabla código×código×z) y nivel 2 (tabla
clase×clase sobre clases elaboradas de nivel 1), valida la primitiva
antes de viajar (CAD), y viajan congeladas ambas tablas y el mapa
nombre→código. El heredero solo re-etiqueta el mapa con sonda corta,
valida en retenido propio y rollback byte-exacto si empeora
(WeightSmith). Símil: heredar la escalera entera y solo cambiar las
etiquetas de los peldaños de abajo; el peldaño de arriba no se toca.

## Mundo y deriva (declarados antes de medir)

Mundo W1 alias+contexto: 48 símbolos, valor oculto Z12 (4 alias por
valor), contexto observable z∈{0,1}, clase nivel 1
a=(v(x)+(1+z)·v(y)) mod 12, ley no dada. Nivel 2: pareja de parejas
((x,y,z1),(u,w,z2)) -> (a+2b) mod 12 con a,b clases de nivel 1; ley y
coeficientes no dados. Padre: vida 1200 experiencias nivel 1 sobre el
75% de parejas + 1200 experiencias nivel 2 con componentes solo de
parejas de entrenamiento, ruido 5% en ambas. Heredero: sonda nivel 1
de 600 experiencias (450 asignar + 150 validación retenida) sobre
parejas de entrenamiento, ruido 5%; sin sonda de nivel 2: componer
debe salir de lo heredado. retenido_ood nivel 2: 2000 cuádruplas
nunca vividas, componentes de las 2304 parejas (incluidas las 576
nunca vividas en nivel 1), evaluación limpia. retenido_ood nivel 1:
576 parejas nunca vividas × 2 contextos = 1152 encuentros limpios,
como no-regresión de las dos primeras puertas. Azar 8,3%.
Supervivencia derivada sobre el retenido nivel 2 en orden sembrado:
energía 20, comida +1, dolor −3, muerte si ≤0. Dolores por 100.
20 semillas, misma corriente para todos los brazos por semilla.
Deriva: 16 símbolos permutan sus valores en la generación del
heredero —cambian los nombres, las leyes código×código×z y
clase×clase no—. Escenario sin deriva como control de no-destrucción.

## Mecanismo candidato (declarado)

1. Padre elabora códigos por intercambiabilidad (perfil sobre
   compañeros (y,z), acuerdo ≥70% en ≥3 compañeros, cierre transitivo)
   y tabla nivel 1 código×código×z por mayoría, como en mundo nuevo.
   Nivel 2: cada pareja de la vida nivel 2 se reduce a su clase
   elaborada de nivel 1 (predicha por la tabla de códigos) y se
   aprende tabla clase×clase por mayoría. Estructura dada declarada:
   sesgo «lo intercambiable es lo mismo» y formas factorizadas
   código-pareja×z y clase-de-pareja×clase-de-pareja; no se dan ley,
   coeficientes, alias ni número de valores.
2. Validación antes de viajar (CAD): primitiva elaborada con las
   primeras 1000 experiencias nivel 1 del padre debe superar a la
   tabla concreta en las últimas 200; si no, viaja la tabla concreta
   de nivel 2 (rollback de viaje).
3. Viajan congeladas: mapa símbolo→código, tabla nivel 1 y tabla
   nivel 2. Bytes que viajan <= 4096: cabecera 16 + 48 símbolos ×
   4 bits + códigos² × 2 contextos × 4 bits + clases² × 4 bits.
4. Heredero: tablas intocables; solo reasigna el mapa símbolo→código
   con la sonda de asignación (450), barridos iterativos (5), empate
   → código heredado. Si el mapa nuevo no supera al heredado en la
   validación retenida nivel 1 (150), rollback byte-exacto al mapa
   heredado. Crédito único: juzgado solo en retenido.

## Brazos de comparación

- base tabla concreta nivel 2 heredada (base sin elaboración):
  memoriza cuádrupla→clase de la vida nivel 2 del padre; el heredero
  no aprende. Bytes: entradas únicas × (4 símbolos×6 bits + 2 z +
  clase 4 bits) + cabecera.
- plano un nivel con re-etiquetado: códigos elaborados y mismo
  re-etiquetado del heredero, pero tabla plana
  código×código×código×código×z1×z2→clase de la vida nivel 2 del
  padre; clave nunca vivida → mayoría global. Mide si componer paga
  frente a abarcar plano con los mismos símbolos.
- herencia ciega escalera: primitiva completa viaja sin reasignar
  mapa.
- destructivo reescribe valores: reasigna mapa como el candidato
  pero además reescribe la tabla nivel 1 con la sonda del heredero
  (450), nivel 2 congelada —actuar sobre los valores—.
- candidato tercera puerta: mecanismo completo.
- constante: control constante, clase mayoritaria de la vida nivel 2
  del padre.
- revuelto: control_revuelto/shuffled, candidato con clases de la
  sonda barajadas; no debe inventar información sobre lo heredado.
- orden barajado: candidato prediciendo con las componentes de
  nivel 2 intercambiadas (b,a) en vez de (a,b); si el orden compone,
  debe caer cerca del azar.
- pieza apagada: candidato con la pieza apagada reproduce la base
  cifra a cifra en ambos escenarios y semillas.
- estructura dada: valores verdaderos del heredero + tablas nivel 1
  y nivel 2 aprendidas de la vida del padre; separa elaborar de
  recibir el símbolo.

Controles declarados: constante, revuelto, orden barajado, pieza
apagada exacta, estructura dada, escenario sin deriva.

## Puerta (declarada antes de medir, no se mueve)

POSITIVO si todo, en media de 20 semillas, umbral_numerico en cada
cláusula:
1. Deriva: candidato nivel 2 >= 90% retenido_ood y mínimo por semilla
   >= 80% (la composición viaja y sobrevive a la deriva de nombres).
2. Deriva: metrica secundaria con umbral: dolores candidato nivel 2
   <= 10/100 y supervivencia >= 90% de semillas vivas, sin cobrar
   supervivencia.
3. Componer y re-etiquetar pagan: en deriva, candidato >= herencia
   ciega + 20 puntos, >= plano + 30 puntos y >= base + 30 puntos.
4. No destruye lo ganado: sin deriva candidato nivel 2 >= 90% y
   >= herencia ciega − 2 puntos; y con deriva candidato nivel 1
   >= 90% retenido_ood (no-regresión de las dos primeras puertas).
5. Bytes candidato <= 4096, <= bytes base / 4 y <= bytes plano / 2.
6. Controles: constante <= 25% en deriva; revuelto <= herencia ciega
   + 2 puntos en deriva; orden barajado <= 25% en deriva; pieza
   apagada = base cifra a cifra en ambos escenarios y semillas;
   estructura dada >= 90% en deriva.
PARCIAL si no POSITIVO pero en deriva candidato nivel 2 >= 70% y
>= herencia ciega + 10 puntos y >= plano + 10 puntos con controles de
la cláusula 6 en verde. NEGATIVO en otro caso. Veredicto honesto
según la puerta literal (veredicto); parada declarada (parada): no se
ajustan vidas (1200+1200), sonda (600), deriva (16 símbolos), ruido,
umbral 70%, barridos ni umbrales tras ver resultados; incidentes se
declaran. Presupuesto CPU declarado: segundos, CPU local. Riesgos:
deriva de nombres, no de la ley; alias exactos con contexto
observable; forma factorizada dada en ambos niveles; supervivencia
derivada de accuracy con energía declarada, no organismo completo.
La sonda del heredero (600) es vida real que la herencia ciega no
gasta: se declara y la cláusula 3 exige ganarle por 20 puntos.

## Límites declarados de antemano

No demuestra lenguaje ni escala ni tercer peldaño; demuestra, si
cruza, que la composición de niveles puede viajar en pocos bytes
sobre las dos puertas ganadas: mundo rico, valores congelados
validados, re-etiquetado con rollback, y el nivel 2 componiendo
sobre símbolos heredados sin sonda propia. Siguiente pieza se
propone sin encolar nada en la cadena: tercer peldaño heredado y/o
deriva de la ley, donde congelar debería fallar.
