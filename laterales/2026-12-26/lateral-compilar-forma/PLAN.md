# Lateral compilar la forma, no el diccionario (2026-12-26), puerta antes de medir

Orden de Antonio 2026-12-26: «Ok, adelante con las tres». Pieza: circuito
de composición escrito con códigos/valores como residuo elaborado
viviendo, con desconfianza graduada en lo escrito. Fuera de la cadena,
sin tocar cadena ni ronda 187, sin commit ni push (sin_push), nada
encolado, repo weights intacto. MCP real (engine/wsplang_mcp_server.py)
usado por stdio validate_plan kind='lateral' antes de medir; propuesta
en MCP-PROPUESTA.md. Checkpoint: results.json.

Hereda: especificación parcial de diccionario NEGATIVO 3/9 (escribir
códigos de la mitad no ahorra vida, ambos cruzan 90% a 1200
experiencias, cuello = tabla código x código 144 celdas; lo mal escrito
envenena 63,2%; compilar todo 100% 0 experiencias 42 B; elaborar todo
99,8% 113 B; candidato diccionario 99,9% 130 B); elaboración simbólica
POSITIVO 9/9 (48 símbolos, valor oculto Z12, 4 alias/valor, clase
(v(x)+v(y)) mod 12 sin dar la ley, held-out OOD 576 parejas nunca
vividas, 20 semillas, tabla 7,7%/1740 B); bloque looped escrito 100%
OOD 160 B; en llama.cpp la forma está escrita (RoPE, atención,
residual, MLP) y el contenido en pesos.

## Pregunta
Si lo escrito es la FORMA de la composición y el residuo elaborado
viviendo son los códigos/valores de los símbolos, ¿se ahorra vida y/o
bytes frente a elaborar todo, y la desconfianza graduada evita el
envenenamiento cuando la forma escrita es ligeramente errónea?

## Mundo y lo escrito (declarados antes)
Mismo mundo elaboración: 48 símbolos, Z12, 4 alias exactos, vida sobre
75% parejas, held-out retenido OOD 576 parejas nunca vividas, ruido vida
5%, 20 semillas, misma corriente de vida por semilla para todos los
brazos (misma generación que lateral-especificacion-parcial, para
contraste directo). Curva experiencias x accuracy en checkpoints
50/100/200/400/800/1200, reelaborando desde el prefijo en cada uno.

Lo escrito candidato = la forma: clase = (v(x)+v(y)) mod 12, es decir
operación de composición y módulo, SIN ningún valor de símbolo. Residuo
elaborado viviendo: asignar un valor en Z12 a cada uno de los 48
símbolos desde las ecuaciones vividas (propagación por restricciones +
mejora coordenada a coordenada maximizando acuerdo con la vida, varios
arranques declarados, selección solo por acuerdo con la vida, nunca
held-out). No se da alias ni agrupación: si dos símbolos comparten
valor, lo descubre la vida.

Brazos:
- elaborar_todo: símbolo aprendido sin forma escrita (ancla anterior).
- candidato_forma: forma escrita correcta + valores elaborados.
- candidato_diccionario: códigos de 24 símbolos escritos + tabla
  elaborada (base del negativo anterior, contraste directo).
- compilar_todo: forma + valores escritos, 0 experiencias (techo).
- tabla concreta, constante, revuelto (candidato_forma con clases
  barajadas), pieza_apagada (= tabla cifra a cifra).
- forma_alterada (control): forma escrita clase=(v(x)+6*v(y)) mod 12,
  sin desconfianza. No es renombrado: el coeficiente 6 colapsa el
  segundo valor a {0,6}, pierde información que ningún reetiquetado de
  códigos puede recuperar; debe caer.
- forma_error_sin_desconfianza: forma escrita ligeramente errónea
  clase=(v(x)+2*v(y)) mod 12, obedecida a ciegas.
- forma_error_con_desconfianza: misma forma errónea escrita, pero el
  aprendiz puede desconfiar con coste declarado: considera la familia
  declarada de formas (v(x)+b*v(y)) mod 12 con b en {1,2,3,5,6,7,11},
  elige forma y valores maximizando acuerdo con la vida menos penalidad
  0,01 por alejarse de la forma escrita (desconfianza graduada), y paga
  1 B extra de artefacto por la forma elegida. Selección solo con vida.

Controles: constante, control revuelto, pieza apagada, forma alterada.
Riesgos: que la forma escrita sea dar la ley (es la hipótesis: en
lenguaje la forma/sintaxis es lo realista de saber, los valores no);
óptimos locales al asignar valores con poca vida; que la desconfianza
sea en realidad buscar la forma en una familia que contiene la
verdadera (coste declarado: familia y penalidad). Parada: CPU pequeña,
minutos; sin ajuste tras medir.

## Métricas y bytes
Accuracy held-out OOD y dolores/100 (=100*(1-accuracy), métrica
secundaria) por checkpoint; experiencias hasta cruzar 90% (primer
checkpoint con media >=90%). Bytes que viajan incluyendo lo escrito,
del artefacto declarado: cabecera 16 B; forma escrita 2 B (operación +
módulo, mismo coste declarado que la ley en compilar todo anterior);
valores 48*4 bits=24 B; candidato_forma 42 B; con desconfianza 43 B;
elaborar_todo 16+24+tabla de códigos (113 B a 1200 en la lateral
anterior); candidato_diccionario 130 B; compilar_todo 42 B; tabla
16+2*parejas vividas.

## Puerta (umbral numérico, antes de medir)
POSITIVO si todo: (1) candidato_forma >=90% held-out en checkpoint
<=400 experiencias; (2) en ese checkpoint supera a elaborar_todo en
>=30 puntos; (3) experiencias hasta 90% del candidato <= 1/3 de las de
elaborar_todo (si elaborar no cruza en 1200, cuenta como >1200);
(4) bytes candidato <= bytes elaborar_todo a 1200 y <=4096;
(5) dolores candidato <=10 en su checkpoint de cruce;
(6) robustez: forma_error_con_desconfianza >=85% a 1200 experiencias;
(7) desconfianza paga: con desconfianza supera a sin desconfianza en
>=30 puntos a 1200; (8) controles constante y revuelto <=25% y
forma_alterada <=40% a 1200; (9) pieza_apagada = tabla cifra a cifra
20/20 en todos los checkpoints; (10) compilar_todo >=99% (ancla).
PARCIAL si candidato_forma >=90% a 1200 y supera a elaborar_todo en
algún checkpoint <=400 por >=30 puntos, sin cumplir todo. Si no,
NEGATIVO. Veredicto literal; incidentes declarados; puerta no se mueve.
