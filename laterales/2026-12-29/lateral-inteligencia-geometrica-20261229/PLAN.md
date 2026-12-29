# Lateral inteligencia geométrica: ejemplos construidos y probados (2026-12-29)

Antonio el 2026-12-29 07:37 CET: si distinguimos un dibujo
geométrico más inteligente que otro, deberíamos dotar al modelo
(usando WSP-Lang y su MCP) de más «inteligencia»; pide construir
ejemplos y probarlos. Definición operativa declarada:
**inteligencia = lo deducido no visto por byte que viaja**,
I = (retenido_ood% − azar%) / bytes × 1000. Misma información,
misma vida, organización distinta: tabla contra símbolo contra
escalera, y el mismo artefacto con la geometría barajada (mismos
bytes, organización destruida) para separar tamaño de organización.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit ni push, nada_encolado, repo weights
intacto, sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con validate_plan
kind='lateral' antes de medir, más server_info y round_status de
solo lectura; fricción que el uso revele se anota en INFORME.md
sin modificar el repo. Checkpoint: results.json. Presupuesto CPU
segundos: 10 semillas y repetición de determinismo.

## Ejemplos declarados

Ejemplo 1, dibujo: roseta de 12 divisiones y cadena de radios
dividiendo por raíz de 2 (tres anillos), 36 puntos. Organización
tabla: coordenadas almacenadas de la mitad de los puntos (los
demás, retenido_ood geométrico: deducirlos o fallar).
Organización receta: parámetros (centro, radio inicial, 12
divisiones, factor) que deducen los 36. Bytes declarados por
codificación: tabla 18 puntos × 2 coordenadas × 2 B = 72 B;
receta 8 B. Control barajado: receta con factor y divisiones
permutados. Error de deducción en mm sobre radio 120 mm.

Ejemplo 2, nano nivel 1: mundo 48 símbolos (12 valores × 4 alias),
4 contextos z=0..3, ley no dada al artefacto: clase =
(v[x] + (1+z)·v[y]) mod 12, ruido 2%. Vida 2400 experiencias,
parejas retenido_ood 25% apartadas antes de vivir. Brazos:
- tabla: memoriza clase mayoritaria por (x,y,z) vivido; no visto,
  clase de reserva. Bytes: 48×48×4 nibbles = 4608 B.
- simbolo: descubre el código de cada símbolo por descenso por
  coordenadas sobre las ecuaciones vividas (forma factorizada
  dada, valores no; sin backprop, sin saber la respuesta).
  Bytes: 48 nibbles de código + 8 B de forma = 32 B.
- barajado (control_revuelto): símbolo con códigos permutados,
  mismos 32 B.
- constante: clase de reserva, 1 B.
Rechazo fuera de mundo: símbolo o contexto fuera de vocabulario
se rechaza, cero alucinación exigido.

Ejemplo 3, escalera nivel 2: clase2 = (c1 izquierda + 2·c1
derecha) mod 12 sobre dos parejas nivel 1. Vida nivel 2: 600
experiencias para aprender la tabla de composición 12×12 por
mayoría (72 B); retenido_ood 2000 cuádruplas nunca vividas.
Brazos: escalera = símbolo nivel 1 + tabla composición (104 B
que viajan); tabla2 = memorizar cuádruplas vividas (bytes
declarados 600 × 3 B = 1800 B, no visto reserva); barajado =
escalera con composición permutada. metrica_secundaria: dolores
por 100 y supervivencia energía 20/+1/−3 sobre retenido nivel 2,
derivada, no puerta; umbral metrica_secundaria reportado:
supervivencia >= 90% y dolores <= 15/100 se anotan sin puerta.
Presupuesto de bytes a igual coste en todos los brazos: bytes
que viajan contados con la codificación declarada.

Qwen real pequeño local: solo lectura si encaja sin sonda nueva;
si no encaja, se declara y no se fuerza (la geometría de un
modelo entrenado no trae la ley de este mundo).

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula, medias de
10 semillas salvo dibujo y rechazo:
1. Dibujo: receta deduce retenido con error <= 1 mm y bytes
   <= tabla/5; tabla deduce 0% de lo no almacenado.
2. Nano: simbolo retenido_ood nivel 1 >= 90%; tabla <= 25%;
   I_simbolo >= 50 × I_tabla; barajado <= 25%; constante <= 25%;
   rechazo 100%.
3. Escalera retenido_ood nivel 2 >= 90% con bytes <= 256;
   tabla2 <= 25%; barajado nivel 2 <= 25%.
PARCIAL si simbolo y escalera >= 70% con rechazo 100%.
NEGATIVO en otro caso; retorno y corrección: volver al último
positivo, cambiar una cosa con puerta nueva declarada antes en
PLAN-CORRECCION.md, repetir hasta positivo sin mover esta puerta.
Parada declarada (parada): no se ajustan semillas, vida, ruido,
bytes ni umbrales tras ver resultados; determinismo repetido
cifras idénticas salvo cpu_seconds. Veredicto honesto (veredicto).
Riesgos: forma factorizada dada al símbolo (descubre valores, no
la forma), alias exactos, clases discretas pocas, inteligencia
definida por nosotros para este mundo, no inteligencia general;
el dibujo es geometría con ley conocida. Siguiente pieza sin
encolar: descubrir la forma, no solo los valores; o aplicar I a
artefactos reales con sonda de conducta.
