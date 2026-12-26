# Lateral alias parciales / contexto (2026-12-26): PARCIAL en la puerta literal

Orden de Antonio: «Si, exploralo» (alias parciales dependientes de
contexto) y «Debemos estar cerca». Fuera de la cadena, ronda 187
intacta, sin commit ni push, repo sin tocar. Puerta declarada en
`PLAN.md` antes de medir y validada con el MCP real por stdio,
`validate_plan kind='lateral'` **17/17** (`mcp_validate.json`).
Evidencia: `experiment.py`, `results.json`. CPU 287,7 s.
Incidente declarado: la primera ejecución se mató por lentitud
(einsum sin optimizar) sin haber visto ningún resultado; se sustituyó
por matmuls matemáticamente equivalentes, verificados cifra a cifra
contra las fórmulas einsum en tensores aleatorios pequeños
(diferencia máxima 3,6e-15), misma puerta y mismos parámetros.

## Mundo y niveles

Hereda la lateral de elaboración simbólica: 48 símbolos, valor primario
oculto Z12 (4 alias/valor), clase suma mod 12 sin dar la ley, 1200
experiencias ruido 5%, held-out 576 parejas nunca vividas, 20 semillas,
misma vida por brazo y nivel. Cada símbolo tiene además valor
secundario oculto distinto. Niveles: L0 exacto; L1/L2/L3 alias parcial
no observable con q=0,10/0,25/0,40 por posición y encuentro (accuracy
esperada exacta sobre la distribución verdadera; techo oráculo = clase
modal conociendo primarios, secundarios y q); C1 contexto observable
z en {0,1} con mitad de símbolos polisémicos; C2 contexto fuerte, los
48 cambian de valor con z=1. B4: códigos suaves EM, p(código|símbolo,z)
top-2 cuantizado + tabla de códigos top-2, capacidad K=16 declarada,
sin ley ni alias ni secundarios ni q. B3 duro, B2 relación y A tabla
anteriores sin cambios, ignorando contexto.

## Curva de degradación (media 20 semillas, held-out nunca vivido)

| nivel | techo | A tabla | B2 relación | B3 duro | **B4 suave/contexto** | B4 sin contexto | estructura dada |
|---|---|---|---|---|---|---|---|
| L0 exacto | 100 | 7,7% | 70,1% | 99,8% | **99,2%** (mín 96,5) | — | 99,9% |
| L1 q=0,10 | 81,1% | 7,8% | 27,6% | 55,5% | **63,8%** (mín 20,2) | — | 81,1% |
| L2 q=0,25 | 56,8% | 8,2% | 9,6% | 11,0% | **12,7%** (mín 7,9) | — | 56,8% |
| L3 q=0,40 | 38,7% | 8,2% | 8,3% | 8,5% | **9,5%** (mín 7,6) | — | 38,7% |
| C1 contexto mitad | 100 | 8,1% | 18,2% | 30,2% | **96,4%** (mín 76,6) | 24,3% | 99,6% |
| C2 contexto fuerte | 100 | 8,0% | 9,3% | 10,7% | **85,6%** (mín 55,8) | 10,8% | 99,7% |

Bytes que viajan: A 1729–1754 B; B3 113 B en L0 pero 376/1052/1169 B
en L1/L2/L3 y 642/1062 B en C1/C2 (se fragmenta: 12,1 códigos en L0,
25,4 en L1, 44,7 en L2, 44,9 en C2); B4 624 B sin contexto, 720 B con
contexto, siempre <= A/2 y <= 4096. Experiencias: 1200 todos.
Dolores B4/100: L0 0,82; C1 3,62; C2 14,36. Controles: constante
7,7–8,2% todos los niveles; revuelto B4 8,5% L0 y 8,6% C2; pieza
apagada = A cifra a cifra en todos los niveles y semillas.

## Puerta literal: PARCIAL (cláusulas 1 y 6 sí; 2, 3, 4, 5 no)

1. Ancla L0 B4 99,2% y B3 99,8% >= 90% ✓ (reproduce la lateral anterior).
2. L1 B4 63,8% < techo 81,1% - 5 ✗.
3. L2 B4 12,7% << techo 56,8% - 7, y solo +1,7 puntos sobre B3 ✗.
4. C1 96,4% >= 90% ✓ pero C2 85,6% < 90% ✗ (sí B3+20 y sin-contexto+15).
5. Bytes ✓; dolores C2 14,36 > 10 y dolores q sobre el techo+7 ✗.
6. Controles ✓.
PARCIAL por la definición declarada: L0 >= 90% y C2 >= 80%.

## Lectura: dónde degrada con gracia y dónde colapsa

- **Contexto observable: degrada con gracia.** Cuando la polisemia se
  puede ver (z), la asignación de código por contexto rescata el
  símbolo: 96,4% con mitad polisémica y 85,6% con remapeo completo,
  frente a 30,2%/10,7% del duro que ignora contexto y 24,3%/10,8% del
  suave sin contexto. La ablación separa las dos aportaciones: lo
  suave solo no basta en C2 (10,8%); el contexto es lo que salva.
  No llega a 90% en C2 y el mínimo por semilla (55,8%) delata óptimos
  locales del EM en algunas semillas, no un techo del mundo
  (estructura dada 99,7%).
- **Ambigüedad no observable: colapsa, y lo suave apenas lo frena.**
  Con q=0,10 el duro ya cae a 55,5% (se fragmenta a 25 códigos) y el
  suave sube solo a 63,8%, lejos del techo 81,1%, con semillas en
  20,2%. Con q=0,25 ambos están en el azar (11,0% / 12,7%) pese a un
  techo de 56,8%: a 1200 experiencias, esta elaboración no identifica
  los códigos cuando el cambio de valor no se puede ver. No es prueba
  de imposibilidad —el techo oráculo muestra que hay señal— es el
  mecanismo medido: sin contexto observable, la intercambiabilidad se
  enturbia por debajo de lo que agrupación dura y EM suave con estos
  reinicios pueden resolver con esta vida.
- El símbolo duro, además de colapsar, deja de comprimir al
  fragmentarse (1052 B en L2 frente a 113 B en L0); B4 mantiene bytes
  constantes por construcción (624/720 B) aunque su accuracy colapse
  en q: bytes sin símbolo no valen nada.

## Límites honestos

- Estructura de arquitectura dada y declarada: forma factorizada
  código-pareja, capacidad K=16, contexto como bit limpio que puede
  cambiar la asignación. En lenguaje el contexto no es un bit ni cada
  símbolo tiene un único secundario; no demuestra lenguaje ni escala.
- El colapso en q es de esta elaboración (agrupación + EM con
  inicialización por filas y 2 reinicios) a 1200 experiencias; otra
  inferencia (EM con recocido, propagación de creencias, más vida)
  podría identificar más. La curva experiencias x q no se midió.
- C2 por debajo de 90% es fallo de optimización medido (mín 55,8%),
  no del mundo; mejorar inicialización por contexto con alineación de
  etiquetas queda como pieza, no como ajuste tras medir.

## Siguiente pieza propuesta (sin encolar, cadena elige)

Eje experiencias x ambigüedad con inferencia más fuerte declarada
(recocido / inicialización por contexto alineada): ¿cuánta vida o qué
inferencia necesita el símbolo suave para acercarse al techo en
q=0,10/0,25 y cruzar 90% en C2, a igual bytes? Y contexto más rico que
un bit (rasgo con varios valores, polisemia gradual). Nada encolado.
