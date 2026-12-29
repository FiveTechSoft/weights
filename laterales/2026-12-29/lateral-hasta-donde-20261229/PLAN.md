# Lateral hasta donde: escalar la inteligencia (2026-12-29)

Antonio el 2026-12-29 08:20 CET: aumenta su inteligencia, tengo
curiosidad de saber hasta donde podemos llegar. Definicion
operativa ya establecida hoy: **inteligencia I = (retenido_ood%
- control_revuelto%) / bytes que viajan x 1000**, en
retenido_ood sellado nunca vivido. Esta lateral escala el mundo
y el alcance hasta encontrar donde rompe: simbolos, contextos,
niveles de composicion, herencia tras deriva y adaptabilidad
tras cambio de ley, con coste de vida y de etiquetas declarado.
Retorno y correccion: si un eje no cruza, volver al ultimo
positivo, cambiar una cosa con puerta nueva declarada antes en
PLAN-CORRECCION.md y repetir sin mover esta puerta; veredicto
honesto si no cruza.

Fuera de la cadena, sin tocar la cadena, ronda 187 intacta,
sin commit ni push (sin_push), nada encolado
(nada_encolado), repo weights intacto, sin tocar roadmap,
tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info y
round_status de solo lectura; friccion que el uso revele se
anota en INFORME.md sin modificar el repo. Checkpoint:
results.json. Presupuesto CPU segundos a minutos: 5 semillas
por configuracion y repeticion de determinismo en una
configuracion. Presupuesto de bytes a igual coste dentro de
cada brazo: bytes que viajan contados con la codificacion
declarada, control revuelto con los mismos bytes. Parada
declarada: no se ajustan semillas, vida, ruido, bytes ni
umbrales tras ver resultados; si no cruza, veredicto honesto
negativo o parcial segun la puerta.

## Mundo y brazos declarados

Mundo base m=12 clases, ley clase = (v[x] + k[z]*v[y]) mod 12,
ruido 2% en la vida, alias barajados (el aprendiz no sabe el
valor), parejas retenido_ood 25% apartadas antes de vivir.
Familia de forma y multiplicadores k dados como gramatica;
valores v descubiertos por descenso por coordenadas con 3
reinicios sobre las ecuaciones vividas, sin backprop y sin
saber la respuesta. Azar 100/12 = 8,33%. Controles en cada
brazo: control_revuelto (mismos bytes, codigos permutados),
constante (clase de reserva), rechazo fuera de mundo 100%
(simbolo o contexto fuera de vocabulario). bytes del artefacto
simbolo+contexto: ceil(S*4/8) + Z + 4. metrica_secundaria:
alcance = combinaciones deducibles S^2*Z y combinaciones por
byte; dolores por 100 y supervivencia energia 20/+1/-3 sobre
retenido del brazo final; umbral metrica_secundaria reportado:
supervivencia >= 90% y dolores <= 15/100 se anotan sin puerta.
Riesgos: ver al final.

Brazos (ejes de escala), candidato y control:
A. Simbolos: alias por valor 2,4,8,16,32 (S=24,48,96,192,384),
   Z=4, k=[1,2,3,4]. Dos regimenes de vida: proporcional
   50 experiencias por simbolo y fija 2400. Se mide retenido_ood,
   I, alcance y donde rompe cada regimen.
B. Contextos: S=96 (alias 8), Z=1,2,4,8, k primeros de
   [1,2,3,4,5,6,7,8], vida proporcional 50/simbolo.
C. Niveles: S=96, Z=4, composicion recursiva clase_L =
   (clase_{L-1}^{izq} + 2*clase_{L-1}^{der}) mod 12, profundidad
   L=1..5 (2^L simbolos por pregunta), preguntas retenido_ood
   con parejas base retenidas, 400 por semilla y nivel.
   Control sin composicion: predecir la clase de la primera
   pareja. Coste: vida extra de composicion declarada 600
   experiencias nivel 2; niveles superiores componen la misma
   regla sin vida nueva.
D. Herencia: S=96, Z=4, fraccion renombrada 25,50,75,100%.
   Heredero identifica cada nombre nuevo con sonda contra un
   ancla no renombrada (ancla, nombre, z) en los 4 contextos,
   1 repeticion; etiquetas = renombrados*4. Valores congelados,
   solo cambia mapa nombre->codigo, mismos bytes. Control
   ciego: mapa viejo sin sonda. Con 100% no hay ancla: se
   declara de antemano que ahi debe romper (limite buscado).
E. Adaptabilidad: S=96, Z=4, coeficiente de composicion cambia
   2->3 y tambien 2->7 (cambio mayor); candidato elige
   coeficiente entre 1..11 con 24 etiquetas de validacion,
   rollback si empeora, mismos bytes. Control sin adaptar.
F. Saturacion: S=96, vida 25,50,100,200 por simbolo; ganancia
   retenido_ood por duplicar vida e I en cada dosis.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula, medias de
5 semillas salvo rechazo:
1. Simbolos vida proporcional: retenido_ood >= 90% hasta
   S=192, control_revuelto <= azar+15, constante <= azar+15,
   rechazo 100%. S=384 se reporta (puede ser el limite).
2. Ruptura por vida fija: con 2400 experiencias, retenido_ood
   en S=384 cae al menos 30 puntos frente a vida proporcional
   en S=384 (el limite es la vida, no la organizacion).
3. Contextos: Z=8 retenido_ood >= 90% con vida proporcional.
4. Niveles: profundidad 4 retenido_ood >= 90% y sin
   composicion <= 40%; profundidad 5 se reporta.
5. Herencia: deriva 75% retenido_ood >= 90% y ciego <= 40%;
   deriva 100% sin ancla <= 40% (limite confirmado, no fallo
   del candidato: sin ancla no hay identidad que heredar).
6. Adaptabilidad: cambio 2->3 y 2->7 corregidos a >= 90% con
   <= 24 etiquetas, sin adaptar <= 40%.
7. Saturacion: duplicar vida de 100 a 200/simbolo gana <= 2
   puntos (techo: la ley misma); I cae al crecer S aunque el
   alcance S^2*Z crece (se reportan ambas cifras).
PARCIAL si clausulas 1,3,4 cumplen y alguna de 2,5,6,7 no.
NEGATIVO en otro caso. Determinismo repetido cifras identicas
salvo cpu_seconds. Veredicto honesto (veredicto). Riesgos:
inteligencia definida por nosotros para mundos miniatura con
ley, no inteligencia general; familia de forma ciclica dada y
valores descubiertos, descubrir la forma a gran escala no se
prueba aqui; cada eje anade vida o etiquetas declaradas, no es
gratis; alias exactos y clases discretas; escalar simbolos en
esta familia no equivale a escalar un LLM real, extrapolar es
hipotesis; I por byte castiga mundos grandes aunque el alcance
crezca, por eso se reporta alcance junto a I. Siguiente pieza
sin encolar: descubrir la forma sin familia dada a S grande, o
ancla minima para herencia al 100%, si la cadena elige.
