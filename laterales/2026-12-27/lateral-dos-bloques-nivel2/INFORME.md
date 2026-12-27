# Lateral dos bloques apilados nivel 2 (2026-12-27): POSITIVO 6/6

Orden de Antonio: «Lanza las tres en paralelo» (pieza 1 de 3). Fuera
de la cadena, ronda 187 intacta, sin commit ni push, repo sin tocar.
Puerta declarada en `PLAN.md` antes de medir, validada MCP real por
stdio `validate_plan kind='lateral'` 17/17 (`mcp_validate.json`).
Evidencia: `experiment.py`, `results.json`. CPU 292 s con contención
de las laterales paralelas.

## Veredicto en una frase

**POSITIVO en la puerta literal (6/6): dos bloques apilados estilo
llama.cpp ejecutan el nivel 2 de la escalera con el contenido
elaborado viviendo —99,76% held-out OOD, idéntico a la escalera
desnuda— y en el mundo asimétrico el orden por fin carga símbolo:
intercambiar las parejas cae a 8,38% contra la verdad original y
sigue en 99,76% contra la verdad intercambiada.**

Símil: ayer un piso del cauce llevaba el símbolo; hoy dos pisos, y
el segundo lee lo que el primero escribió en el residual. Como la
ley de nivel 2 es asimétrica (a+2b), quién va primero importa: la
posición deja de ser fontanería y pasa a cargar significado, justo
la ablación que el mundo simétrico de un nivel no podía hacer
(atención uniforme aún 95,3% ayer; hoy 8,95%).

## Mundo y construcción

Mismo mundo que la escalera: 48 símbolos, Z12 oculto, 4 alias,
nivel 1 (v(x)+v(y)) mod 12, nivel 2 (a+2b) mod 12 asimétrico, leyes
no dadas. Vida 1200+1200 experiencias ruido 5%, held-out 2000
cuádruplas nunca vividas, 20 semillas, azar 8,3%.

Forma dada: secuencia [x,y,u,w,QUERY] con marcadores de posición;
bloque 1 reduce cada pareja a su clase en los tokens y/w (cabeza 1 al
anterior, cabeza 2 a sí mismo, MLP AND suave escribe CLASS1);
bloque 2 en QUERY atiende a y/w y su MLP compone clases a logits.
Contenido descubierto viviendo: códigos por intercambiabilidad
(media 12,05, número no dado), tabla nivel 1 y tabla nivel 2 por
mayoría. Solo eso se compila a pesos; sin entrenamiento, sin código
de terceros.

## Resultados (media 20 semillas, held-out nivel 2)

| brazo | accuracy | dolores/100 | bytes |
|---|---|---|---|
| **dos_bloques** | **99,76%** (mín 98,0%) | 0,24 | 201 viajando; 3.811 materializados |
| C escalera desnuda | 99,76% (mín 98,0%) | 0,24 | 185 |
| A tabla concreta | 8,26% | 91,74 | 4.215 (ayer) |
| B plano código^4 | 13,00% | 87,00 | 2.957 (ayer) |
| constante / pieza apagada | 8,26% / =A 20/20 | | |
| revuelto / aleatorio | 8,18% / 8,14% | | |
| orden swap vs verdad original | 8,38% | | |
| orden swap vs verdad swap | 99,76% | | |
| atención uniforme | 8,95% | | |
| sin marcadores | 10,74% | | |
| sin bloque1/2, sin MLP1/2, sin atención1/2, sin código | 8,5% todos | | |
| sin RoPE / sin RMS | 19,67% / 19,71% | | |

Sondas: atención bloque 1 al token correcto 0,92–0,98 por cabeza;
CLASS1 decodifica la clase de nivel 1 en y/w al 99,87/99,88%; unidad
MLP1 dominante correcta 100%; atención bloque 2 de QUERY a y/w
0,9957/0,9975; ranuras A2/B2 decodifican a/b al 99,87/99,88%; unidad
MLP2 dominante = pareja de clases correcta 99,75%; margen de logits
10,03, probabilidad sampler a la clase correcta 0,9971, entropía
0,0052. Traza semilla 0: cuádrupla [9,0,1,38], códigos [1,0,1,0],
a=b=5, atención1 y 0,974/0,985, w 0,925/0,956, CLASS1 y/w =5/5,
atención2 0,995/0,996, unidad MLP2 (5,5), predicción 3 correcta,
prob. 0,9996.

## Puerta literal: POSITIVO 6/6

99,76 ≥ 90; a 0 puntos de C desnuda y +91,5/+86,8 sobre A/B;
bytes 201 ≤ 4096 y ≤ 1,25×185, dolores 0,24 ≤ 10, materializados
3.811 ≤ 4096; sondas todas ≥ umbral; orden carga (8,38 ≤ 25,
99,76 ≥ 90, uniforme 8,95 ≤ 25); controles ≤ 25%, pieza apagada =A
20/20, ablaciones de bloque/MLP/código ≤ 25%. Ningún umbral movido.

## Lectura

- El segundo piso no pierde el símbolo: dos bloques = escalera
  desnuda cifra a cifra en media y mínimo. La forma transformer
  ejecuta códigos de códigos, no solo un nivel.
- El orden carga cuando la ley es asimétrica: swap contra verdad
  original al azar, swap contra su verdad intacto, atención
  uniforme y sin marcadores al azar. Ayer, mundo simétrico, la
  posición era fontanería; hoy es parte del símbolo. RoPE/RMS sin
  ellos cae a ~19,7% (acoplamiento forma-pesos: los pesos
  precompensan RoPE y las escalas RMS; no es símbolo en RoPE).
- Coste de la forma: descripción 201 B frente a 185 desnuda (+9%),
  pero materializar dos bloques cuesta 3.811 B dispersos, 19× la
  descripción. El cauce en dos pisos sigue barato de describir y
  caro de desplegar.

## Incidentes declarados

Primer run completo matado por contención CPU con las laterales
paralelas antes de ver cifras. Diagnóstico semilla 0: el MLP1
disparaba también en x/u/QUERY y contaminaba el residual de QUERY
(atención bloque 2 uniforme 0,26); corrección de forma con flags de
posición que suprimen cada MLP fuera de su token (intención ya
declarada en el plan) y constantes de escala recalculadas por
álgebra de normas, en dos enmiendas en `PLAN.md`. Puerta intacta;
las constantes se calibraron con sondas de semilla 0, no ajustando
umbrales sobre held-out.

## Límites honestos

Forma factorizada dada en ambos niveles y sesgo de
intercambiabilidad; alias exactos; dos bloques con pesos escritos
por fórmula no son un LLM ni demuestran lenguaje/escala ni ganancia
en la cadena; el contenido sigue elaborado fuera (códigos y tablas
viviendo) y la forma solo lo ejecuta: no aprende la ley ni descubre
la forma. Materializados cota inferior sin índices.

## Siguiente pieza propuesta (sin encolar, cadena elige)

Tres bloques para el nivel 3 con la misma puerta (¿sigue el coste
materializado creciendo ~19× por piso o se amortiza?) y/o dos
bloques con alias parciales y contexto observable, donde el nivel 1
degradaba con gracia: ¿el segundo piso amplifica o amortigua el
error del primero? Nada encolado.
