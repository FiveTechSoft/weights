# Lateral especificación parcial (2026-12-26), puerta declarada antes de medir

Orden de Antonio 2026-12-26: «Pues sigue, no te detengas, lanza agentes,
pero yo creo que estamos cerca». Pieza: compilar lo sabido y elaborar el
residuo. Fuera de la cadena, sin tocar cadena ni ronda 187, sin commit ni
push (sin_push), nada encolado, repo weights intacto. MCP real
(engine/wsplang_mcp_server.py) usado por stdio validate_plan kind='lateral'
antes de medir; propuesta en MCP-PROPUESTA.md. Checkpoint: results.json.

Hereda: transpilador a pesos PARCIAL (especificación completa compila
100% held-out, 0 experiencias, 24 bits; límite: la especificación ES la
ley); elaboración simbólica POSITIVO (48 símbolos, valor oculto Z12, 4
alias/valor, clase (v(x)+v(y)) mod 12 sin dar la ley, 1200 experiencias
ruido 5%, held-out OOD 576 parejas nunca vividas, 20 semillas; tabla
7,7%/1740 B, símbolo aprendido 99,8%/113 B, estructura dada 99,9%).

## Pregunta
Con especificación parcial —compilamos la parte conocida y el organismo
elabora viviendo solo el residuo— ¿se cruza held-out OOD con menos
experiencias y bytes que elaborando todo, y sin fragilidad cuando lo
escrito es incompleto o ligeramente erróneo?

## Mundo y niveles de especificación (declarados antes)
Mismo mundo elaboración: 48 símbolos, Z12, 4 alias exactos, ley no dada
al aprendiz salvo lo escrito en cada nivel, vida sobre 75% parejas,
held-out retenido OOD 576 parejas nunca vividas, ruido vida 5%, 20
semillas, misma corriente de vida por semilla para todos los brazos.
Curva experiencias x accuracy en checkpoints 50/100/200/400/800/1200
(reelaborando desde el prefijo de vida en cada checkpoint).

Lo escrito (especificación) = códigos verdaderos de 24 símbolos (2 alias
por valor, elegidos por semilla), SIN la tabla de composición ni la ley:
el residuo a elaborar es asignar código a los otros 24 por
intercambiabilidad anclada a los escritos y aprender la tabla
código x código viviendo. Niveles:
- 0% escrita: elaborar todo viviendo (B3 símbolo, ancla).
- Parcial 50%: candidato compilar parcial + elaborar residuo.
- Parcial con error: igual, pero 6 de los 24 códigos escritos están
  permutados (erróneos); el candidato puede corregir un código escrito
  si su fila vivida coincide >=70% en >=3 compañeros con otro código
  escrito y <50% con el suyo (regla declarada antes).
- 100% escrita: compilar todo (códigos + suma mod 12 escritos), 0
  experiencias, ancla techo.
- Especificación alterada (control): códigos escritos permutados por
  completo y sin corrección; debe caer (se lee lo escrito).

## Brazos
elaborar_todo (B3), candidato_parcial, candidato_error, compilar_todo,
tabla concreta, constante, revuelto (candidato con clases barajadas),
pieza_apagada (= tabla cifra a cifra), especificacion_alterada.
Controles: constante, control revuelto, pieza apagada, especificación
alterada. Riesgos: que lo escrito envenene (error), que los bytes de la
especificación anulen el ahorro, óptimos de agrupación con poca vida.
Parada: CPU pequeña, minutos; sin ajuste tras medir.

## Métricas y bytes
Accuracy held-out OOD y dolores/100 (=100*(1-accuracy), métrica
secundaria) por checkpoint; experiencias hasta cruzar 90% (primer
checkpoint con media >=90%); bytes que viajan del artefacto real
incluyendo especificación escrita: cabecera 16 B + códigos escritos
24*(6 bits id+4 bits código)=30 B + códigos aprendidos 24*4 bits=12 B +
tabla código x código 12x12*4 bits=72 B = 130 B candidato; elaborar todo
16+24+72=112 B aprox según códigos descubiertos; compilar todo 16+24+2
(ley suma mod12 declarada 2 B)=42 B; tabla 16+2*parejas vividas.

## Puerta (umbral numérico, antes de medir)
POSITIVO si todo: (1) candidato_parcial >=90% held-out en checkpoint
<=400 experiencias; (2) en ese checkpoint supera a elaborar_todo en
>=10 puntos; (3) experiencias hasta 90% del candidato <= 1/2 de las de
elaborar_todo (si elaborar no cruza en 1200, cuenta como >1200);
(4) bytes candidato <=4096 y <=1,5x bytes elaborar_todo a 1200;
(5) dolores candidato <=10 en su checkpoint de cruce;
(6) robustez: candidato_error >=85% a 1200 experiencias;
(7) controles constante, revuelto y especificación alterada <=25% a
1200; (8) pieza_apagada = tabla cifra a cifra 20/20;
(9) compilar_todo >=99% con 0 experiencias (ancla).
PARCIAL si candidato >=90% a 1200 y supera a elaborar_todo en algún
checkpoint <=400 por >=10 puntos, sin cumplir todo. Si no, NEGATIVO.
Veredicto literal; incidentes declarados; puerta no se mueve.
