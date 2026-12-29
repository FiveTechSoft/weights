# Hacia el tamano de C: que nos falta (2026-12-29)

Antonio: «elaboralo». Todo con MCP (`validate_plan` 17/17
antes de medir, y 17/17 en cada correccion; ronda 187
intacta, nada encolado, sin push).

## Facil

Escalar el mundo es barato; lo caro es que la forma no te
la den. Con la ley dada, crecer de 24 a 1536 simbolos
mantiene 99,64% de lo nunca vivido si la vida crece con el
mundo (3,12 experiencias/simbolo); con vida escasa
(0,78/simbolo) cae a 44,52% en cualquier escala: rompe el
hambre, no la organizacion. Descubrir coeficientes entre
144 candidatas tambien es barato (100% incluso con hambre,
validacion de 200). El muro aparece cuando la ley verdadera
esta fuera de la familia que buscas: familia lineal sobre
ley con interaccion deduce 8,88%, azar; ampliar la familia
buscando un parametro mas lo rescata a 93,71%, pagando 13x
coste de busqueda. C es eso a lo grande: gramatica y
semantica abiertas, familia no dada, excepciones.

## Cifras (10 semillas, 2000 preguntas selladas/celda)

| S simbolos | Vida/simbolo | Experiencias | OOD sellado | Bytes | Alcance | Alcance/byte | I |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 3,12 | 75 | 100,00% | 18 | 1.152 | 64,0 | 5107,2 |
| 96 | 3,12 | 300 | 100,00% | 54 | 18.432 | 341,3 | 1701,9 |
| 384 | 3,12 | 1.198 | 99,50% | 198 | 294.912 | 1489,5 | 463,4 |
| 1536 | 3,12 | 4.792 | 99,64% | 774 | 4.718.592 | 6096,4 | 118,6 |
| 1536 | 0,78 | 1.198 | 44,52% | 774 | 4.718.592 | 6096,4 | 47,3 |
| 1536 | 1,56 | 2.396 | 90,41% | 774 | 4.718.592 | 6096,4 | 107,0 |

Control revuelto ~7,6-8,1%, constante ~7,7% en todas.
Composicion: nivel 2 en S=384 ya es 384^4 x2 preguntas
posibles; el alcance gramatical explota solo, si los
codigos estan atados.

Referencia C-mini de hoy: receta 32 B, OOD 99,67%,
I=2252,8, alcance 600.475 programas, 18.764,8
combinaciones/byte. Para igualar ese alcance/byte con
nuestra familia (alcance/byte ~4S) harian falta ~4.700
simbolos, artefacto ~2.350 B y ~14.600 experiencias a
3,12/simbolo: alcanzable en miniatura. Pero C completo no
esta acotado y deduce programas reales: ahi no llegamos
escalando simbolos, llegamos descubriendo familia.

## Forma dada contra descubierta

- Coeficientes: 144 candidatas, forma verdadera 100% de
  semillas con vida 0,78-6,25/simbolo, OOD 43,8% con hambre
  a 99,84% con vida 3,12. Coste validacion 28.800.
- Familia equivocada: ley con interaccion 3*xa*xb, familia
  lineal OOD 8,88%; ampliada buscando d en 0..12 elige el
  verdadero 100% y OOD 93,71%, coste 2.600 frente a 200.
- Cada parametro de familia nuevo multiplica candidatas y
  coste de busqueda; gramatica abierta es ese producto sin
  techo declarado.

## Que falta, en orden

1. Familia descubierta, no dada: gramatica/semantica que
   el aprendiz proponga y valide sellado, con coste de
   busqueda controlado (el cuello medido hoy).
2. Vocabulario y mundo reales atados a simbolos con vida
   suficiente por simbolo (~3 experiencias minimo en esta
   familia; hambre = colapso a ~44%).
3. Composicion abierta con excepciones y contexto ambiguo
   sin perder lo atado (herencia/adaptabilidad ya positivas
   en miniatura).
4. Escala: es lo facil; alcance crece cuadratico y la vida
   necesaria solo lineal con el vocabulario.

## Veredicto

Principal NEGATIVO honesto por defecto de algebra propio
(formula despejada al reves; OOD ~7-8% todo). Correccion 1
PARCIAL: escala/hambre/controles cruzan, coeficientes mas
baratos de lo declarado. Correccion 2 POSITIVO 3/3: el
muro es la familia. Limite: ley ciclica miniatura, familia
ampliada tambien declarada por nosotros; C real abierto no
demostrado, extrapolacion hipotesis.
