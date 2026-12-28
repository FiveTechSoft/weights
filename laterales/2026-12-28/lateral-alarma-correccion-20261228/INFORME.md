# Lateral alarma silueta + corrección mínima automática (2026-12-28)

Antonio el 2026-12-28 14:05 CET: siguiente, retorno y
corrección hasta positivo. Último positivo main 4004634:
silueta alarma sin etiquetas, no corrige, formas uniformes
invisibles. Esta pieza une silueta y etiquetas mínimas
(main 78b62f0): si la sombra alarma, pedir etiquetas y
corregir solo el peldaño; si la sombra es uniforme, sonda
emparejada mínima programada de 6 que escala solo si hace
falta. Mismo peldaño nivel 4: A,B 0..11 uniformes, heredada
A+2B mod 12, ruido 5%, 2000 ensayos por escenario y brazo,
mezcla declarada 70% sin cambio + 5% cada deriva. Fuera de
cadena, ronda 187 intacta, nada encolado, sin commit/push.
Puertas en PLAN.md y PLAN-CORRECCION.md, cada una validada
MCP validate_plan 17/17 antes de medir (server_info y
round_status solo lectura). Determinismo exacto al repetir.

Símil fácil: un vigilante que mira la sombra en la pared
(384 salidas sueltas, sin preguntar a nadie). Si la sombra
se deforma, llama al técnico con 96 preguntas emparejadas y
arregla solo ese peldaño. Si la sombra no cambia, cada
chequeo hace solo 6 preguntas de rutina: si encajan con lo
heredado o con un coeficiente nuevo, no gasta más; si no
encajan con ningún coeficiente, entonces sí llama al
técnico. Preguntar siempre 96 por rutina sería el
comparador siempre_etiquetar.

## Política medida

1. Silueta 384 salidas sueltas, alarma chi-cuadrado > 24,725.
2. Si alarma: biblioteca 96 etiquetas (48 elegir + 48
   validar, aceptar solo validación >= 85%); si valida
   < 85%, tabla por mayoría reutilizando etiquetas hasta
   total 600.
3. Si no alarma: sonda 6 etiquetas, puntuar coeficientes
   A+cB; quedarse si heredada >= 5/6, aceptar coeficiente
   nuevo si >= 5/6 y ventaja >= 3, escalar a biblioteca/tabla
   en otro caso.

## Principal PARCIAL, corrección POSITIVO 4/4

Principal (biblioteca heredada de los positivos):
corrección y detección cruzaron —cada deriva >= 93,2%,
mezcla OOD 99,46%, falsas alarmas 0,75%— pero etiquetas de
mezcla 81,3 > 60 de la puerta, ahorro 44,7% frente a
siempre_etiquetar (147,0). Diagnóstico: las tablas de 600
en xor y constante dominaban el coste (60 de 81 puntos); la
biblioteca omitía la familia constante degenerada (tenía
A+0B y 0A+B, ninguna constante), así que una deriva
constante solo se corregía memorizando la tabla.

Corrección 1, una sola cosa con la misma puerta: añadir las
12 constantes a la biblioteca. **POSITIVO 4/4.**

| escenario | alarma | etiquetas | OOD final |
|---|---|---|---|
| sin cambio | 0,75% | 9,1 | 100,0% |
| coeficiente (invisible) | 1,0% | 9,7 | 99,92% |
| intercambio (invisible) | 0,9% | 101,9 | 100,0% |
| umbral (invisible) | 0,9% | 91,9 | 93,2% |
| producto | 100% | 96,3 | 100,0% |
| xor fuera | 95,4% | 600 | 97,7% |
| constante | 100% | 97,0 | 100,0% |

Mezcla candidata: OOD 99,54%, etiquetas medias 56,2,
dolores 0,46, supervivencia (OOD >= 85%) 99,34%.
Siempre_etiquetar con la misma biblioteca: OOD 99,87%,
etiquetas 121,8. Ahorro de etiquetas 53,9% corrigiendo
casi igual (-0,33 puntos OOD de mezcla). Escalada
innecesaria sin cambio 3,25%. Solo_alarma sin sonda:
coeficiente 9,11%, intercambio 8,88%, umbral 50,58% —la
sonda programada es necesaria, no decorativa—. Uniforme
nula alarma 0,9%, rechazo fuera de mundo 5/5.

Discrepancia de conteo declarada: la biblioteca real del
código tiene 46 candidatas (no 47 como se venía contando:
1 heredada + 11 A+cB + 12 cA+B + 11 producto + 11 umbral),
58 tras añadir constantes; bytes reales 544 + 58x12 =
1240 B <= 1536 B (el plan estimó 59/1252 con el conteo
heredado). La puerta de bytes cruza igual; el conteo
correcto es 46 -> 58.

## Límites sin maquillar

- Umbral es el punto débil: 93,2% porque en 13,1% de
  ensayos la sonda de 6 encaja >= 5/6 con la heredada por
  azar (la heredada ya acierta 50% ahí) y no escala.
- Xor sigue costando 600 etiquetas de tabla: la alarma
  detecta y declara desconocida (95,4%), corregir forma
  fuera no degenerada sigue siendo memorizar.
- Las 384 salidas sueltas por chequeo no cuentan como
  etiquetas; si mirar cuesta vida en la semilla, ese coste
  no está medido aquí.
- Mezcla 70/5 declarada: si la deriva fuera frecuente, el
  ahorro baja (por escenario, intercambio/umbral/producto
  gastan ~96-102, casi como siempre_etiquetar).
- Biblioteca contiene intercambio/umbral/producto y ahora
  constantes por construcción; A,B uniformes aproxima el
  nivel 3 real; supervivencia derivada del OOD, no régimen
  semilla; cinco peldaños no son lenguaje.

## Siguiente pieza sin encolar

Biblioteca por etapas (24 etiquetas primero, escalar a 96
solo si no valida) para bajar intercambio/umbral/producto;
o tabla desconocida más barata extrayendo estructura de la
tabla memorizada; o alarma+sonda en la semilla larga con
A,B no uniformes. Lo elige la cadena, nada encolado.
