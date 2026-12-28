# Laterales 2026-12-28 — preservación

Ocho piezas fuera de la cadena, con puerta declarada antes de medir
donde hubo medición, sin tocar la ronda 187, el roadmap, el MCP,
`tests/test_wsplang_model_fails.py` ni los workflows. Se excluyen
binarios, `__pycache__/`, clones, caches, logs,
`data/nanowsp_key.npz` y el texto protegido del libro de la lápida
(la extracción fue solo en memoria; `experimento.py` lee el PDF local
de Antonio, que no viaja).

## Las dos puertas ganadas hoy

Contexto: el 2026-12-27 la primera puerta —mundo más rico en la
semilla— dio POSITIVO 7/7 (alias+contexto observables: 93,9 % OOD,
6,1 dolores, 100 % supervivencia, 207 B). Hoy, a pregunta de Antonio
(«cuál sería la segunda puerta… busca la solución», «ya tenemos dos
puertas, dijiste tres, ¿cómo acceder a la tercera?»), cayeron la
segunda y la tercera.

1. **lateral-herencia-sin-destruir-20261228 — POSITIVO 6/6, segunda
   puerta.** Separar elaboración de acción: valores heredados
   congelados y validados antes de viajar (CAD), la forma actúa solo
   sobre el mapa nombre→código que viaja, rollback byte-exacto si el
   retenido empeora (WeightSmith). Con deriva de 16 nombres:
   96,2 % / 3,8 dolores / 100 % supervivencia / 207 B, frente a
   herencia ciega 49,7 %/0 % y reescribir valores 75,4 %/35 %.
   Reescribir valores destruye incluso sin deriva (76,1 %/45 %).
   Símil: heredar la receta intacta y solo re-etiquetar los frascos.
2. **lateral-tercera-puerta-20261228 — POSITIVO 6/6, tercera puerta.**
   La composición viaja: heredar la escalera entera (nivel 1 y
   nivel 2 congelados y validados) y solo re-etiquetar los peldaños
   de abajo. Con deriva de nombres, el heredero compone nivel 2 sin
   sonda propia: 93,0 % OOD / 7,0 dolores / 100 % supervivencia /
   279 B, frente a plano 9,4 %/3.318 B, herencia ciega 30,6 % y
   destructivo 59,5 %. Orden barajado cae al azar (8,4 %): el orden
   compone. Límite honesto de ambas: deriva de nombres, no de la ley;
   dos peldaños no son aún la escalera del lenguaje.

## La lápida de Arjona (libro compartido por Antonio vía Drive)

3. **lateral-lapida-20261228 — NEGATIVO.** Nano-artefacto desde el
   libro solo: tabla bigrama 1,059 bpb/121.922 B gana a la forma
   sefirot 1,295 bpb/43.071 B; el grafo barajado rinde igual (1,294).
   Como inspiración de forma sí, como dataset no basta.
4. **lateral-lapida-grafico-20261228 — PARCIAL.** Deducciones reales
   no escritas así en el libro, forzadas por la construcción: dos
   cadenas ÷√2 reproducen los seis radios con error ≤1 mm (control
   barajado p=0,001); el hueco sur orienta la pieza sin ambigüedad;
   la estrella sola no tiene giro, lo ponen prolongaciones y letras.
   No se deduce proporción áurea ni asignaciones sefirot/letras
   (pareidolia medida). Medido sobre la reconstrucción del libro,
   no sobre la piedra.
5. **lateral-lapida-inteligencia-20261228 — PARCIAL.** La forma viaja
   en ~16 B de parámetros (611 B el programa entero) y deduce 120
   puntos exactos y los radios a <1 mm: compresión 127× frente a la
   tabla. Comparable a nuestro símbolo de 113 B; texto equivalente,
   una receta de taller de unas 20 palabras. La inteligencia está en
   la fórmula, no en la tinta.
6. **lateral-lapida-organismo-20261228 — NEGATIVO en la puerta
   declarada, por hambre de vida.** El motor orgánico sin trampas
   (solo tokens y contexto): con 1.200 experiencias, 42,4 % OOD
   frente a tabla 8,1 %, hueco sur y orientación 100 %, pureza
   angular 100 %; con 4× vida, las doce posiciones exactas, 100 %
   OOD en parejas nunca vividas, 196 B frente a 2.801 de tabla.
   No obtiene el ÷√2 numérico ni significado: sefirot y doctrina no
   están en las marcas.

## Revisiones de la noche del 27 (no preservadas hasta ahora)

7. **lateral-superalesha-20261227 — revisión llm.asm.** Inferencia
   bare-metal UEFI en ensamblador/SASS SM86 sin Linux ni CUDA;
   Qwen4-35B-A3B en RTX 3090 a 149,0 tok/s según su repo (la cifra
   viral 300+ no está en su tabla). Licencia MITNC-1.0, no copiar
   sin revisión. X bloqueó el post; contenido no inventado.
8. **lateral-matthewsiper-20261227 — revisión CAD + WeightSmith.**
   Continual Abstraction Discovery: extraer primitivas reutilizables
   de los programas que sobreviven, validarlas sin cambiar
   comportamiento y reutilizarlas. WeightSmith (MIT): un LLM escribe
   programas que editan pesos con rollback; Sudoku-Extreme completo
   con cero entrenamiento (cifras de autores), en texto inglés
   entrenar gana. De aquí salieron las dos ideas de la segunda
   puerta. X bloqueó el post; contenido no inventado.

## Cómo generalizar (propuesta, nada encolado; la cadena elige)

Las tres puertas están ganadas en miniatura y con deriva de nombres.
Generalizar es subir cada eje sin romper los otros, con puerta
declarada antes de medir y controles (pieza apagada, barajado,
constante, base figura a figura) en cada paso:

1. **Deriva de ley, no solo de nombres.** La ley misma cambia entre
   generaciones (p. ej. la composición rota un paso, o una clase se
   parte en dos). Hipótesis: valores congelados + re-etiquetado ya
   no basta; hace falta detectar qué peldaño dejó de validar en
   retenido y re-elaborar solo ese peldaño, con rollback del resto.
   Puerta: heredero ≥90 % OOD, dolores ≤10, supervivencia 100 %,
   bytes que viajan ≤2× los de deriva de nombres; control
   re-elaborar todo debe cobrar más bytes o dolores.
2. **Más peldaños.** Nivel 3 y 4 sobre la escalera heredada, sin
   sonda propia de los niveles altos. Puerta: OOD ≥90 % en cada
   nivel nuevo, bytes sublineales frente a tabla plana, orden
   barajado al azar en cada nivel. Si un nivel exige sonda propia,
   ahí está el cuello medido, no en la herencia.
3. **Mundo texto.** Alias+contexto sobre texto retenido: símbolos
   elaborados que viajan y se re-etiquetan con deriva de vocabulario,
   artefacto juzgado solo en retenido (bpb y bytes, como vectores
   que pagan: 4,1275 bpb/4.078 B). Puerta: cruzar ≤4,20 bpb con
   herencia y deriva, no solo en una generación.
4. **Semilla con herencia.** Llevar las tres puertas al régimen
   semilla largo (heredero/fresco, deriva larga, nivel 5): mundo
   alias+contexto en la semilla, valores congelados validados,
   escalera que viaja. Puerta: la de la cadena —heredero ≥90 %,
   dolores ≤10, supervivencia sin cobrar— sin tocar la ronda en
   curso; entra solo si la cadena lo elige.

Orden propuesto por coste/riesgo: 1 y 2 en miniatura primero
(baratos, falsables), luego 3, y 4 solo cuando 1–3 aguanten.
Nada encolado sin aprobación de Antonio o elección de la cadena.
