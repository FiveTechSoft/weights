# PLAN — Extraer la inteligencia de Qwen con nuestro MCP (2026-12-29)

Lateral fuera de la cadena, pedida por Antonio («extrae la inteligencia
de qwen 4, usa nuestro mcp»). Cadena y ronda 187 intactas, sin commit
ni push, nada encolado, repo weights intacto, no se toca la cadena.
Scratch: este directorio. Puerta declarada aquí ANTES de medir y
validada con el MCP real (`validate_plan kind='lateral'` por stdio);
también se ejercita `model_summary` del MCP sobre el modelo real antes
de medir. Servidor no tocado; propuesta de mejora si el uso la revela.

## Honestidad del modelo disponible local

En esta máquina NO hay ningún Qwen4: el único Qwen local es
Qwen2.5-0.5B (`models/Qwen2.5-0.5B`, 24 capas, hidden 896, vocab
151936, safetensors BF16). El Qwen4 de Antonio vive en su iMac con
Windows y no es accesible desde aquí. Se extrae del Qwen disponible
local y se declara así; nada de lo medido se atribuye a Qwen4.
Sin descargar nada, solo lectura/inferencia CPU, sin entrenar.
Sin copiar pesos como destino: el artefacto extraído es código
simbólico pequeño (códigos por palabra + vectores de relación),
no una copia ni destilación de pesos para reutilizar el modelo.

## Pregunta

¿Qué inteligencia se puede extraer de un LLM real en forma de
estructura/organización/relaciones que viaje en bytes y deduzca lo
nunca visto, medida con nuestra escala común
I = (sellado − revuelto)/bytes×1000 y alcance combinaciones/byte?
¿Qué se extrae y qué no?

## Sondas selladas de relaciones (declaradas antes)

6 relaciones escritas a mano sin mirar salidas del modelo, 20 pares
cada una: capital-de, plural, pasado, comparativo, antónimo,
moneda-de. Pares partidos determinísticamente: 12 de vida (train)
y 8 sellados por relación, sin solape de pares. Vocabulario cerrado:
todas las palabras de los pares (≤240). Las palabras selladas aparecen
solo en pares sellados como combinación nueva; sus códigos se extraen
del diccionario del modelo (eso es la extracción), pero ningún par
sellado se usa para aprender la relación.

Extracción: embedding de cada palabra (media de subtokens, declarado),
proyección PCA a dim 8 ajustada solo sobre el vocabulario cerrado,
códigos int8 cuantizados por palabra. Vector de relación = media de
(código B − código A) en los 12 pares de vida, int8. Artefacto que
viaja: códigos de palabras + 6 vectores de relación. Bytes contados:
n_palabras×8 + 6×8. Presupuesto de bytes ≤ 4096.

Predicción sellada: dado A y la relación, candidato entre los 8 B
sellados de esa relación (8 vías, azar 12,5%): el de código más
cercano a código(A)+vector. 48 preguntas selladas. Es la medida en
retenido, fuera de distribución (OOD) respecto a los pares de vida:
combinaciones nunca vividas. Métrica secundaria con umbral declarado:
brecha sellado − revuelto ≥ 25 puntos (se reporta contra ese umbral,
no gobierna el veredicto).

## Controles

- Revuelto: vectores de relación barajados entre relaciones con
  semilla declarada 0, mismos bytes; no debe cruzar.
- Constante: predecir siempre el primer candidato (12,5%).
- Forma sin contenido: misma arquitectura con pesos aleatorios
  (semilla 0), misma extracción; si deduce igual, es forma, no
  contenido aprendido.
- Pieza apagada: repetir la extracción determinista reproduce las
  cifras cifra a cifra (checkpoint `results.json`).
- Sin clase / clase revuelta equivalentes declarados: revuelto de
  arriba y constante cubren el control sin relación.

## Puerta literal (antes de medir)

POSITIVO si todo:
1. Sellado del artefacto extraído ≥ 50% (azar 12,5%).
2. Revuelto ≤ 25% y constante ≤ 25%.
3. Real − pesos aleatorios ≥ 30 puntos.
4. Bytes del artefacto ≤ 4096.
5. Pieza apagada reproduce cifra a cifra.

PARCIAL si controles limpios (2,5) y sellado entre 35% y 50%.
NEGATIVO en cualquier otro caso. Veredicto honesto, la puerta no se
mueve tras medir. Si NEGATIVO/PARCIAL: retorno y corrección, volver
al último positivo, cambiar una cosa con puerta nueva declarada antes
(p. ej. representación de capa media en contexto, o dim mayor),
repetir hasta el positivo o declarar el muro.

## Alcance e I

I del artefacto y alcance: combinaciones deducibles = palabras del
vocabulario × 6 relaciones, por byte. Comparación honesta: I del
modelo entero si viajara él (bytes del safetensors según
`model_summary`) para la misma deducción sellada: concentrada contra
extensa, mundos distintos declarados.

## Presupuesto, riesgos, parada

CPU: embeddings de ≤240 palabras + modelo aleatorio, minutos.
Riesgos: polisemia, palabras partidas en subtokens, relaciones que el
embedding no codifica como traslación (antónimo), PCA dim 8 puede
aplastar la relación, un solo modelo pequeño 0,5B no Qwen4.
Parada declarada: si el modelo no carga en CPU se declara el
incidente y no se sustituye el mundo en silencio. Nada encolado en
la cadena; siguiente pieza solo propuesta en el informe.
