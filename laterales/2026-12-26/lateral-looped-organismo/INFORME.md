# Lateral looped-organismo: bloque looped escrito en mundo de composición (2026-12-26)

Pieza 1 de Antonio «Lanza lateral looped y mejora MCP». Puerta declarada en
PLAN.md antes de medir y validada con el MCP real del repo por stdio
(`validate_plan kind='lateral'`, 17/17, `mcp_validate.json`). Repo, cadena y
ronda 187 intactos; sin commit ni push; nada encolado.

## Mundo elegido y por qué

Composición, no deriva larga: la candidata 1 del informe Looped WSP pide un
paso de algoritmo en pesos con bucle hasta punto fijo en mundo de la
semilla, y componer propaga el estado un paso por bucle como la ola del
laberinto; la deriva larga mezcla dosis y olvido y oscurecería la
atribución. Sendero de L signos-función f ∈ {const0, const1, identidad,
flip}, f(x)=a XOR (b AND x), estado inicial 0, final 1 = envenena. El
organismo come o salta. Componer no es conmutativo: el orden importa.

Pieza: bloque looped d=9 [const,x,x²,a,b,p,k,sp,sk], una cabeza que busca
el vecino izquierdo (score −100x_j²+200x_i·x_j−200x_j), MLP de 6 unidades
tau escritas analíticamente que componen el estado y limpian el scratch.
Cada bucle propaga un signo; con todo conocido no cambia nada.

## Cifras exactas (experiment.py, results.json, 222,72 s CPU con contención)

Exactitud de decisión (comer ⇔ no envenena), comprobado en L=8 exhaustivo
y retenido OOD mayor:

| L | n | looped | constante | revuelto | abl. cabeza | abl. MLP | base sufijo | base tabla |
|---|---|---|---|---|---|---|---|---|
| 8 | 65536 exh. | 1,0000 | — | — | — | — | — | — |
| 16 | 2000 | 1,0000 | 0,4885 | 0,5245 | 0,4885 | 0,4885 | 0,9290 | 0,4885 |
| 32 | 2000 | 1,0000 | 0,5005 | 0,4855 | 0,5005 | 0,5005 | 0,9380 | 0,5005 |
| 64 | 2000 | 1,0000 | 0,5145 | 0,5040 | 0,5145 | 0,5145 | 0,9370 | 0,5145 |
| 128 | 2000 | 1,0000 | 0,4975 | 0,5120 | 0,4975 | 0,4975 | 0,9495 | 0,4975 |
| 256 | 1000 | 1,0000 | 0,4670 | 0,4740 | 0,4670 | 0,4670 | 0,9470 | 0,4670 |

Atención completa hasta L=64, gather en 128/256 tras verificar: diferencia
máxima atención completa contra gather 0,0 exacto en L=16/32/64 (n=200) y
spot-check 128/256 (n=20) — e^-100 se pierde en float64. Punto fijo:
diferencia de estado con 2x y 4x bucles 0,0 exacto en todo L.

Supervivencia (60 semillas × 100 episodios, muerte a 10 dolores):

| brazo | L=32 sup./comidas/dolores | L=128 sup./comidas/dolores |
|---|---|---|
| looped | 100,0 % / 49,25 / 0,00 | 100,0 % / 49,63 / 0,00 |
| constante | 0,0 % / 9,87 / 10,00 | 0,0 % / 9,27 / 10,00 |
| revuelto | 0,0 % / 9,95 / 10,00 | 0,0 % / 10,47 / 10,00 |
| ablación cabeza | 0,0 % / 9,87 / 10,00 | 0,0 % / 9,27 / 10,00 |
| ablación MLP | 0,0 % / 9,87 / 10,00 | 0,0 % / 9,27 / 10,00 |
| base sufijo (144 B) | 93,3 % / 47,85 / 5,78 | 90,0 % / 49,12 / 6,12 |
| base tabla (160 B) | 0,0 % / 9,87 / 10,00 | 0,0 % / 9,27 / 10,00 |

Bytes: looped 36 pesos no nulos, viajan 160 B dispersos (4 B/no nulo +
cabecera 16) constantes con L; materializados densos float64 205 entradas
= 1.640 B, y estado por episodio (L+1)·9·8 B (18.504 B en L=256). Bases a
igual presupuesto o menor: sufijo m=3, 64 celdas de cuota aprendidas de la
experiencia exhaustiva en L=8 (cuotas solo 0/0,5/1), 144 B; tabla exacta
48 entradas de L=8, 160 B, inútil fuera de L=8.

## Puerta, cláusula a cláusula, e incidentes declarados

1. L=8 exhaustivo 100 %: **cruza** (65536/65536).
2. Retenido L=16..256 exactitud ≥0,99: **cruza**, 1,0000 en todos.
3. Supervivencia ≥90 % y dolores ≤10: **cruza** (100 %, 0,00); comidas ≥60:
   **no cruza** (49,25/49,63) y es imposible: solo ~50 % de bayas alimentan
   en 100 episodios, techo del oráculo ≈50 y el looped lo alcanza exacto
   (come todas las seguras, cero dolores). Incidente de diseño mío: copié
   el umbral ≥60 de la cadena sin escalarlo al mundo. No se mueve tras medir.
4. Punto fijo ≤1e-12 a 2x/4x: **cruza**, 0,0.
5. Atención completa vs gather ≤1e-20: **cruza**, 0,0.
6. Controles ≤10 % resueltas y exactitud ≤0,85: **cruza** (0 % resueltas,
   exactitud 0,467–0,525), con la salvedad de que «resuelta» incluye
   comidas ≥60, imposible, así que esa mitad es vacua; la exactitud sí
   atribuye. Ambas ablaciones colapsan a comer-siempre, idénticas al
   constante: ablación de cabeza o de MLP deja p=0.
7. Bases ≤10 % resueltas: cruza (0 %, vacuo como arriba); margen de
   comidas ≥20 sobre la mejor base en L=128: **no cruza**, 49,63−49,12=0,51.
   La base sufijo a 144 B es fuerte: 93–95 % de exactitud, sobrevive 90–93 %;
   donde pierde es en dolores (6,12 vs 0,00) y exactitud, no en comidas.
8. Bytes que viajan ≤156: **no cruza**, 160. Incidente: la primera corrida
   omitía Wq[const,1]=1 y el término −100x_j² no entraba (atención completa
   50 %, gather 100 %; `results-incidente1.json`); corregido a la fórmula
   declarada en el PLAN sin mover la puerta, el no nulo extra deja 160 B
   frente a los 156 que conté en el plan. Bases 144/160 B ≤160 reales.

## Veredicto: PARCIAL bajo la puerta literal; mecanismo POSITIVO

El bloque looped escrito compone exacto fuera de tamaño (8→256, 32x),
punto fijo exacto, controles y ablaciones a nivel de constante, y viaja en
160 B constantes frente a un estado materializado que crece con L. Pero la
puerta tal como la declaré no cruza entera: dos cláusulas eran inalcanzables
o mal contadas por mí (comidas ≥60 sobre el techo del mundo; 156 B) y una
era real y falla (margen de comidas sobre la base sufijo: la cuota por
sufijo a igual bytes casi iguala en comidas; la ventaja del looped es
exactitud y cero dolores, no comer más). Llamarlo POSITIVO sería mover la
puerta tras medir.

## Límites honestos

- La ley se conoce y se escribe, no se aprende ni se descubre: prueba la
  pieza de composición, no el aprendizaje de la semilla (sin trampas).
- Signos-función más artificiales que clase×lado×olor; la base sufijo es
  forma reducida fiel del store/cuota, no el organismo del repo.
- Codificación dispersa 4 B/no nulo es convención declarada; x² y el score
  ~100L² crecen con L (float64 aguanta de sobra a 256, límite declarado).
- Coste: bucles O(L) secuenciales y atención completa O(L²) — L=64 completo
  tardó 17,7 s/2000 senderos frente a 8,5 s en L=128 con gather (tiempos
  con contención de CPU, no benchmark limpio). Escribir barato, ejecutar no.
- La base sufijo fuerte avisa: en mundos donde el sufijo reciente casi
  decide, la cuota compite a igual bytes; el looped gana donde el estado
  lejano importa y en dolores, que es donde la cadena está atascada.

## Qué entraría como candidato con puerta (nada encolado)

1. Bloque looped de composición en el organismo: estado compuesto con bit
   conocido k y limpieza de scratch, en mundo clase×lado×olor o sendero.
   Puerta corregida: exactitud ≥0,99 en tamaño retenido mayor, supervivencia
   ≥90 %, dolores ≤10, comidas ≥90 % del techo oráculo del mundo (no un
   número copiado), punto fijo 0,0 a 2x/4x, controles ≤0,85, bytes que
   viajan contados desde las matrices antes de declarar el umbral.
2. Comparación contra cuota por sufijo a igual bytes como base obligada en
   composición: si la cuota iguala en dolores, la pieza no paga sus bytes.
La cadena elige; nada de esto se encola sin aprobación.

Evidencia: PLAN.md, experiment.py, results.json, results-incidente1.json,
mcp_validate.json, MCP-PROPUESTA.md en esta carpeta.
