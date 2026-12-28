# Lateral herencia sin destruir (2026-12-28): POSITIVO 6/6 — congelar valores, re-etiquetar nombres

Orden de Antonio 2026-12-28 07:52 CET: «cuál sería la segunda puerta
—herencia que no destruya al actuar—, qué se te ocurre, busca la
solución». Fuera de la cadena, ronda 187 intacta, sin commit ni push,
repo sin tocar. Puerta declarada en `PLAN.md` antes de medir (con una
enmienda de control declarada antes de medir) y validada con el MCP
real por stdio, `validate_plan kind='lateral'` **17/17**
(`mcp_validate.json`). Evidencia: `experiment.py`, `results.json`.
CPU 4,2 s.

## La idea

Lo que destruyó hasta ahora fue actuar sobre los valores heredados:
vetar (76,7/64,48/9,50), escribir, graduar, dudar al nacer
(86,7/63,22/13,22), forma en semilla. La solución: **separar
elaboración de acción**. Los valores viajan congelados; la forma actúa
solo sobre los bytes que viajan —el mapa nombre→código—. La primitiva
se extrae del artefacto que sobrevive y se valida antes de viajar
(CAD); el heredero la revalida en retenido propio y si empeora,
rollback byte-exacto a lo heredado (WeightSmith, crédito único en
retenido). Símil: heredar la receta intacta y solo re-etiquetar los
frascos cuando cambian de sitio; no reescribir la receta con cada
comida.

## Prueba

Mundo W1 alias+contexto (48 símbolos, Z12, contexto observable, ley
no dada). Padre vida 1200; heredero sonda 600 (450 asignar + 150
validación retenida); retenido OOD 1152 encuentros nunca vividos;
20 semillas. Deriva: 16 símbolos permutan sus valores en la generación
del heredero —cambian los nombres, la ley código×código×z no—.
Escenario sin deriva como control de no-destrucción.

Mecanismo candidato: (1) primitiva elaborada con 1000 experiencias del
padre debe superar a la tabla concreta en las últimas 200 para viajar
(validación CAD; pasó 20/20, 81,0% frente a 28,8% en retenido del
padre); (2) tabla de valores congelada e intocable en vida del
heredero; (3) solo se reasigna el mapa símbolo→código con la sonda,
empate → código heredado; (4) si el mapa nuevo no supera al heredado
en la validación retenida, rollback byte-exacto (en deriva nunca hizo
falta, 0/20; sin deriva protegió en 10/20).

## Resultados (media 20 semillas, retenido nunca vivido)

Deriva de alias:

| brazo | accuracy | dolores/100 | supervivencia | bytes |
|---|---|---|---|---|
| base tabla concreta heredada | 8,4% | 91,6 | 0% | 2170 |
| herencia ciega (sin re-etiquetar) | 49,7% | 50,3 | 0% | 207 |
| destructivo (reescribe valores con su sonda) | 75,4% | 24,6 | 35% | 207 |
| **candidato congelado validado + rollback** | **96,2%** (mín 93,8%) | **3,8** | **100%** | **207** |
| ablación sin validación | 96,2% | 3,8 | 100% | 207 |
| estructura dada | 97,0% | 3,0 | 100% | — |
| constante / revuelto | 8,4% / 28,3% | — | — | — |

Sin deriva: candidato **95,5%**/4,5 dolores/100% supervivencia,
herencia ciega 93,9%/6,1/100%, destructivo 76,1%/23,9/45%. La pieza
no solo no destruye lo que funcionaba: re-etiquetar con la sonda
repara errores del mapa del padre (reasignó 0,95 símbolos de media
sin deriva, 14,2 con deriva de 16). Pieza apagada = base cifra a
cifra en ambos escenarios y semillas.

## Puerta literal: POSITIVO, 6/6 cláusulas

Deriva candidato 96,2% ≥90% (mín 93,8% ≥80%); dolores 3,8 ≤10,
supervivencia 100% ≥90% sin cobrarla; separación paga: +46,5 puntos
sobre herencia ciega (≥20) y +20,7 sobre destructivo (≥10); sin
deriva 95,5% ≥90% y ≥ ciega −2, supervivencia 100%; bytes 207 ≤4096
y ≤2170/2; controles: constante 8,4% ≤25%, revuelto 28,3% ≤ ciega
+2 (no inventa información), pieza apagada exacta, estructura dada
97,0% ≥90%. Ningún umbral ajustado tras medir.

## Lectura: la segunda puerta tiene forma

Reescribir los valores con la vida ruidosa del heredero destruye
incluso sin deriva (93,9% → 76,1%, supervivencia 100% → 45%): es el
mismo gesto que falló en la semilla, medido aquí aislado. Congelar
los valores y actuar solo sobre el mapa que viaja convierte la deriva
de nombres en un problema de re-etiquetado soluble con sonda corta,
y la validación con rollback hace que actuar no pueda empeorar lo
heredado en retenido. La herencia que no destruye no es dudar de lo
heredado ni reescribirlo: es no tocar los valores y validar cada
byte que cambia antes de que viaje.

## Límites honestos

- La deriva probada es de alias (nombres), la que la forma sabe
  absorber por diseño; una deriva de la ley misma —que la tabla
  código×código cambie— no la prueba este lateral y exigiría otra
  puerta: ahí congelar valores sería el error.
- El candidato gasta sonda de 600 experiencias que la herencia ciega
  no gasta; declarado en el plan y cobrado en la cláusula 3 (+20
  puntos exigidos, +46,5 medidos). Parte de la ganancia sin deriva
  (95,5 frente a 93,9) es vida extra reparando el mapa, no solo
  herencia.
- La ablación sin validación rindió igual en deriva y 0,1 puntos más
  sin deriva: validar+rollback no pagó en accuracy aquí; su valor
  medido es de protección (revuelto quedó en 28,3%, sin inventar
  información), y ni eso fue completo: con la sonda barajada la
  validación también estaba barajada y el rollback no rescató hasta
  la herencia ciega (49,7%). Validar protege si el retenido es
  honesto.
- Sesgo de arquitectura encaja con W1 como en mundo nuevo;
  supervivencia derivada de accuracy con energía declarada, no
  organismo completo con hambre real ni deriva de la semilla.

## Siguiente pieza propuesta (sin encolar, la cadena elige)

Llevar alias+contexto y esta herencia —valores congelados validados,
acción solo sobre el mapa, rollback en retenido— al mundo de la
semilla con la puerta entera como no-regresión; y puerta separada
para deriva de la ley, donde congelar debería fallar y habría que
descongelar con validación. Nada encolado.
