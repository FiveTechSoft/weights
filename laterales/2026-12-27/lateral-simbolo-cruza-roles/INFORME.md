# Lateral símbolo que cruza roles (2026-12-27): PARCIAL en la puerta literal

Orden de Antonio: «Usa agentes y exploralo». Fuera de la cadena, ronda
187 intacta, sin commit ni push, repo sin tocar. Puerta declarada en
`PLAN.md` antes de medir, validada con el MCP real por stdio,
`validate_plan kind='lateral'` **17/17** (`mcp_validate.json`).
Evidencia: `experiment.py`, `results.json`. CPU 20,2 s. Sin incidentes;
ningún umbral ajustado tras medir.

## Pregunta y diseño

La auditoría anti-atajo de hoy: con vida de roles fijos, roles
intercambiados colapsa a 8,33% azar; solo rescata declarar la
simetría (98,85%). Aquí: ¿puede descubrirse viviendo? Cuatro brazos a
igual vida total (1200 experiencias, ruido 5%, 20 semillas) e igual
artefacto: sin simetría; declarada (respaldo transpuesto siempre);
descubierta (1080 + 120 experiencias sonda en 60 parejas vividas en
ambos órdenes, usadas solo para la posterior Beta de simetría,
respaldo activo solo si confianza >= 0,80); variada (orientación
aleatoria 50/50, sin respaldo). Dos leyes: simétrica (a+b) mod 12 y
asimétrica (a+2b) mod 12, donde transponer es falso.

## Resultados (media 20 semillas, azar 8,3%)

Ley simétrica:

| brazo | en rol | roles intercambiados | bytes |
|---|---|---|---|
| sin simetría | 97,92% | **8,33% = azar** | 329 |
| declarada | 97,92% | 99,31% | 329 |
| **descubierta** | **95,94%** | **98,54%** (mín 95,49%) | 335 |
| variada | 90,21% | 95,43% | 332 |

Confianza posterior simétrica 0,903 (55/60 acuerdos de media),
respaldo activo en 20/20 semillas. Descubierta queda a 0,77 puntos de
declarada intercambiado, pagando sus 120 sondas de la misma vida.

Ley asimétrica (control de desconfianza):

| brazo | en rol | roles intercambiados |
|---|---|---|
| sin simetría | 100% | 8,33% |
| declarada | 100% | 8,33% (transponer no rescata: es falso) |
| **descubierta** | **99,79%** | 8,33% honesto |
| variada | 21,42% | 63,72% |

Confianza posterior asimétrica 0,107 (5,6/60 acuerdos), respaldo
desactivado en 20/20 semillas: desconfía, no envenena en rol
(99,79% frente a 100% sin simetría) y no finge cruce donde no lo hay.
Dato lateral: variada en ley asimétrica fragmenta los códigos
(44,6 códigos, 1038 B) y colapsa en rol: vivir ambos roles sin
representación de valor rompe la agrupación cuando la ley no es
simétrica.

Controles: constante 8,33% intercambiado; revuelto descubierta
7,54% intercambiado simétrico; pieza apagada = tabla A cifra a cifra
20/20. Dolores <= 10 en toda evaluación que cruza el 90%.

## Puerta literal: PARCIAL

Cruzan 1 (descubierta 98,54% intercambiado, 95,94% en rol), 3
(colapso sin simetría 8,33%), 4 (desconfianza asimétrica completa),
5 (variada 95,43%), 6 (controles) y 7 (bytes <= 4096, dolores).
**Falla la cláusula 2 en su parte de bytes**: descubierta viaja en
335,3 B de media frente a declarada 329 B, más del +1 byte declarado
—con 120 experiencias menos de memoria agrupa un poco peor (24,25
códigos frente a 24)—. La parte de exactitud de la cláusula 2 sí
cruza (0,77 puntos). Veredicto PARCIAL según lo declarado, sin mover
la puerta: la simetría se descubre viviendo y la desconfianza
funciona; el coste honesto son las sondas y 6 bytes.

## Lectura

El símbolo atado al rol no necesita que le declaren la simetría:
60 parejas vividas en ambos órdenes bastan para que la posterior
separe 0,90 de 0,11 y el artefacto cruce roles al 98,54% sin perder
en rol. Lo que sigue dado es la forma candidata (respaldo
transpuesto como hipótesis); lo descubierto es si vale en este
mundo, y la desconfianza graduada impide aplicarla donde es falsa.
Variada también cruza en simétrica (95,43%) pero es la vía frágil:
en asimétrica destruye la agrupación. Posterior + desconfianza es la
pieza que viaja; vivir ambos roles a ciegas, no.

## Límites honestos

- Las sondas no entran en perfil ni tabla, por diseño declarado: si
  entraran, parte del cruce sería memoria RxL directa. Un organismo
  real tendría que decidir ese reparto; aquí está declarado, no
  resuelto.
- Alias exactos, leyes de un paso, forma candidata dada. Descubrir
  «es simétrica» no es descubrir la ley ni una representación de
  valor que cruce roles en leyes asimétricas (ahí seguimos a azar
  intercambiado, honestamente).
- Con ruido mayor la posterior puede no separar 0,80; no medido.

## Siguiente pieza propuesta (sin encolar, cadena elige)

Representación de valor compartida entre roles para la ley
asimétrica (código como posición en escala aprendida de las
ecuaciones vividas, sin dar la ley), misma auditoría: puerta
>= 90% intercambiado asimétrico o el cruce sigue necesitando
simetría. Y curva sondas/ruido de la posterior. Nada encolado.
