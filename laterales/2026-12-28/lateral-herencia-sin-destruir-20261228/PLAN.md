# Lateral herencia sin destruir (2026-12-28), puerta declarada antes de medir

Orden de Antonio 2026-12-28 07:52 CET: «cuál sería la segunda puerta
—herencia que no destruya al actuar—, qué se te ocurre, busca la
solución». Contexto medido: elaborar en semilla NEGATIVO (la acción
destruye), herencia con duda NEGATIVO, forma en semilla NEGATIVO peor,
acciones de régimen NEGATIVO; mundo nuevo alias+contexto POSITIVO
93,9/6,1/100/207 B. CAD: extraer la primitiva del artefacto que
sobrevive y validarla sin cambiar comportamiento. WeightSmith:
rollback byte-exacto y crédito único en retenido. Fuera de la cadena,
sin_tocar_cadena, ronda 187 intacta, sin_push, sin commit ni push,
nada_encolado, repo weights intacto, sin tocar
tests/test_wsplang_model_fails.py ni workflows, data/nanowsp_key.npz
intacto. MCP real del repo (engine/wsplang_mcp_server.py) usado por
stdio con validate_plan kind='lateral' antes de medir. Checkpoint:
results.json.

## Idea: separar elaboración de acción

Lo que destruyó hasta ahora fue actuar sobre los valores heredados:
vetar, escribir, graduar, dudar al nacer, reescribir la tabla con la
vida ruidosa del heredero. La solución propuesta: los valores viajan
congelados y la forma actúa solo sobre los bytes que viajan —el mapa
nombre→código—, nunca sobre la tabla de valores. La primitiva se
extrae del padre, se valida antes de viajar (CAD) y el heredero la
revalida en retenido propio; si empeora, rollback byte-exacto a lo
heredado (WeightSmith). Símil: heredar la receta intacta y solo
re-etiquetar los frascos cuando cambian de sitio; no reescribir la
receta con cada comida.

## Mundo y deriva (declarados antes de medir)

Mismo mundo W1 del lateral mundo nuevo: 48 símbolos, valor oculto
Z12 (4 alias por valor), contexto observable z∈{0,1}, clase
(v(x)+(1+z)·v(y)) mod 12, ley no dada. Padre: vida 1200 experiencias
sobre el 75% de parejas, ruido 5%. Heredero: sonda de 600 experiencias
(450 para asignar, 150 de validación retenida) sobre las mismas
parejas de entrenamiento, ruido 5%; retenido_ood: 576 parejas nunca
vividas × 2 contextos = 1152 encuentros limpios. Azar 8,3%.
Supervivencia derivada sobre el retenido en orden sembrado: energía
20, comida +1, dolor −3, muerte si ≤0. Dolores/comidas por 100.
20 semillas, misma corriente para todos los brazos por semilla.

Dos escenarios: (a) deriva de alias: en la generación del heredero,
16 símbolos elegidos al azar permutan sus valores entre sí —cambian
los nombres, la ley código×código×z no cambia—; (b) sin deriva:
valores idénticos a los del padre (control de no-destrucción: la
pieza no debe estropear lo que ya funcionaba).

## Mecanismo candidato (declarado)

1. Extracción: el padre elabora códigos por intercambiabilidad
   (perfil sobre compañeros (y,z), acuerdo ≥70% en ≥3 compañeros,
   cierre transitivo) y tabla código×código×z por mayoría, como en
   mundo nuevo. Estructura dada declarada: sesgo «lo intercambiable
   es lo mismo» y forma factorizada código-pareja×z; no se dan ley,
   coeficientes, alias ni número de valores.
2. Validación antes de viajar (CAD): primitiva elaborada con las
   primeras 1000 experiencias del padre debe superar a la tabla
   concreta en las últimas 200 (retenido del padre); si no, viaja la
   tabla concreta (rollback de viaje). Si pasa, viaja la primitiva
   elaborada con las 1200.
3. Heredero: tabla de valores congelada, intocable durante su vida.
   Solo se reasigna el mapa símbolo→código con la sonda de asignación
   (450): barridos iterativos (5) que eligen para cada símbolo el
   código que mejor predice sus experiencias de sonda en ambos roles
   con la tabla congelada; empate → código heredado (conservador).
4. Validación del heredero y rollback: si el mapa reasignado no
   supera al mapa heredado en la validación retenida (150), rollback
   byte-exacto al mapa heredado. Crédito único: la mejora se juzga
   solo en retenido, nunca en la sonda de asignación.

Bytes que viajan <= 4096: candidato = cabecera 16 + 48 símbolos ×
4 bits + códigos² × 2 contextos × 4 bits (mismo artefacto que mundo
nuevo, ~207 B); base concreta = cabecera 16 + entradas únicas del
padre × 17 bits.

## Brazos de comparación

- base tabla concreta heredada (base sin elaboración): tabla
  (x,y,z) del padre viaja tal cual; el heredero no aprende.
- herencia ciega: primitiva del padre viaja sin reasignar mapa; el
  heredero actúa con los códigos del padre.
- destructivo reescribe valores: reasigna mapa como el candidato
  pero además reescribe la tabla código×código×z con la sonda del
  heredero (450 experiencias) —actuar sobre los valores, lo que
  destruyó en la semilla—.
- candidato congelado validado con rollback: mecanismo completo.
- ablación sin validación: reasigna mapa sin validación de viaje ni
  rollback del heredero; mide qué protege validar.
- constante: control constante, clase mayoritaria de la vida del padre.
- revuelto: control_revuelto/shuffled, candidato con clases de la
  sonda barajadas; debe caer cerca del azar o al rollback.
- pieza apagada: candidato con la pieza apagada reproduce la base
  cifra a cifra en ambos escenarios y semillas.
- estructura dada: códigos = valores verdaderos del heredero + tabla
  aprendida de la vida del padre con valores del padre; separa
  elaborar de recibir el símbolo.

Controles declarados: constante, revuelto, pieza apagada exacta,
estructura dada, escenario sin deriva como control de no-destrucción.

## Puerta (declarada antes de medir, no se mueve)

POSITIVO si todo, en media de 20 semillas, umbral_numerico en cada
cláusula:
1. Deriva: candidato >= 90% retenido_ood y mínimo por semilla >= 80%
   (heredero cruza la puerta tras la deriva).
2. Deriva: metrica secundaria con umbral: dolores candidato <= 10/100 y
   supervivencia >= 90% de semillas vivas, sin cobrar supervivencia.
3. Separación paga: en deriva, candidato >= herencia ciega + 20
   puntos y candidato >= destructivo + 10 puntos (congelar valores y
   re-etiquetar nombres gana a no tocar nada y a reescribir valores).
4. No destruye sin deriva: candidato >= 90% y >= herencia ciega
   − 2 puntos, supervivencia >= 90% (validar+rollback protege lo que
   ya funcionaba).
5. Bytes candidato <= 4096 y <= bytes base / 2.
6. Controles: constante <= 25% en deriva; revuelto <= herencia ciega
   + 2 puntos en deriva (enmienda declarada antes de medir: con
   rollback, una sonda barajada no puede caer al azar, queda
   protegida en lo heredado; el control honesto es que no invente
   información por encima de lo heredado); pieza apagada = base cifra
   a cifra en ambos escenarios y semillas; estructura dada >= 90%
   en deriva.
PARCIAL si no POSITIVO pero en deriva candidato >= 70% y >= herencia
ciega + 10 puntos con controles de la cláusula 6 en verde. NEGATIVO
en otro caso. Veredicto honesto según la puerta literal (veredicto);
parada declarada (parada): no se ajustan vida, sonda, deriva (16
símbolos), ruido, umbral 70%, barridos ni umbrales tras ver
resultados; incidentes se declaran. Presupuesto CPU declarado:
segundos, CPU local. Riesgos: la deriva de alias es la deriva que la
forma sabe absorber por diseño (nombres cambian, ley no); una deriva
de la ley misma no la prueba este lateral y exigiría otra puerta. El
sesgo de arquitectura encaja con W1 como en mundo nuevo; supervivencia
derivada de accuracy con energía declarada, no organismo completo con
hambre real. La sonda del heredero (600) es vida real que la herencia
ciega no gasta: se declara, y la cláusula 3 exige ganarle por 20
puntos para que la sonda pague.

## Límites declarados de antemano

No demuestra que la cadena gane con esta pieza en su mundo actual;
demuestra, si cruza, que hay una forma de heredar que no destruye:
valores congelados validados antes de viajar, acción solo sobre el
mapa que viaja, rollback si el retenido empeora. Siguiente pieza se
propone sin encolar nada en la cadena: llevar alias+contexto y esta
herencia al mundo de la semilla con la puerta entera como
no-regresión.
