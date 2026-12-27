# Lateral: frontera compilar / escribir pesos / entrenar (2026-12-27)

Ordenada por Antonio: "Usa agentes y pruebAlo todo", sobre arXiv:2612.29121
(WSP con LLMs en actividad humana: escribir pesos pierde contra entrenar
incluso con 10% de datos; coste 3,3-50 kWh frente a ~6 Wh, cifras de los
autores). Fuera de la cadena, ronda 187 intacta, sin commit ni push,
sin tocar el árbol del repo, nada encolado. MCP de WSP-Lang usado para
validar este plan (validate_plan kind='lateral') antes de medir;
propuesta de mejora en MCP-PROPUESTA.md, sin tocar el servidor.

## Pregunta
En pequeño, ¿dónde está la frontera? Compilar una ley conocida frente a
escribir pesos sin conocer la ley (prior + feedback, como el LLM de
2612.29121) frente a entrenar estándar, mismo mundo compositivo,
midiendo exactitud OOD, datos/experiencias consumidos y coste.
Coste = tiempo CPU medido como proxy declarado, NO kWh inventados;
también se cuentan consultas de feedback y ejemplos vistos.

## Mundo (el del transpilador a pesos, 2026-12-25)
Entrada (K 0..7, S 0..3, M 0..3), salida clase 0..7.
t = (B[K] + S) mod 8, B permutación oculta por semilla.
M=0: y=t. M=1: y=7-t. M=2: y=(t+3) mod 8. M=3: y=t XOR 1.
128 combinaciones; vida 64, retenido/OOD 64 nunca vividas ni entrenadas,
estratificado por semilla; 20 semillas. Vida = 200 experiencias
(muestreo con reemplazo de las 64 combinaciones de vida).
Checkpoint reanudable: resultados por semilla en results.json.

## Brazos, igual presupuesto
Presupuesto que viaja: descripción ≤ 512 bytes por brazo (se declara
descripción y materializado por separado). Datos disponibles: las mismas
200 experiencias de vida para todo brazo que use datos.
- (a) compilar ley conocida: el compilador lee SOLO la especificación
  (B y reglas) y genera pesos ReLU por fórmula, 0 experiencias,
  sin buscar sobre retenidos. Descripción 24 bits (B = 8×3).
- (b) escribir pesos sin conocer la ley, prior: el escritor conoce la
  forma (arquitectura y reglas M) pero NO B; escribe B = identidad
  (prior genérico) y genera los mismos pesos por la misma fórmula.
  0 experiencias. Es el análogo en pequeño de "solo conocimiento previo".
- (c) escribir + feedback: desde el prior, el escritor recibe solo la
  exactitud agregada sobre las combinaciones de vida (nunca etiquetas
  por combinación ni retenidos) y hace hill-climbing por intercambios
  de dos valores de B, máximo 200 consultas de feedback declaradas.
  Cada consulta = evaluar 64 combinaciones; se cuentan consultas y
  equivalentes de etiqueta (consultas × 64).
- (d) entrenar estándar: MLP (16→16→8) Adam, 300 épocas, las 200
  experiencias. Parámetros contados; int8 ≤ 512 bytes.
- (e) entrenar con 10% de datos: mismo MLP, 20 experiencias, 300 épocas
  (análogo al "incluso con 10%" de 2612.29121).
- (f) control constante: clase mayoritaria de vida.
- (g) control especificación alterada/shuffled: compilar con B
  permutada al azar; debe caer. Control revuelto declarado.
- (h) control barajado de etiquetas: entrenar con etiquetas de vida
  barajadas; debe caer a azar en retenido.

## Puerta (gate) declarada antes de medir, y parada
POSITIVO si todo:
1. compilar exactitud retenido/OOD ≥ 90 % con 0 experiencias y
   tiempo CPU compilado < tiempo entrenado / 10.
2. escribir-prior exactitud retenido < 50 % (sin ley no hay símbolo).
3. entrenar-10% supera a escribir-prior en ≥ 20 puntos en retenido
   (dirección de 2612.29121 en pequeño).
4. escribir+feedback: si alcanza ≥ 90 % retenido, lo hace con
   ≥ 50 consultas (el coste se desplaza a búsqueda/feedback, no
   desaparece); si no alcanza 90 %, también cruza esta cláusula.
5. controles: constante < 50 %, especificación alterada < 50 %,
   etiquetas barajadas < 50 % en retenido.
Métrica secundaria con umbral declarado: exactitud en vida del brazo
compilado ≥ 90 %; y se reportan exactitud retenido de entrenar completo
y de escribir+feedback, tiempos CPU de todos los brazos, consultas y
ejemplos vistos, bytes de descripción y materializados.
Si no cruza: PARCIAL o NEGATIVO dicho así, sin mover la puerta; parada
declarada al cerrar los 20 semillas, sin reintentar con otra receta.
Veredicto honesto bajo la puerta.

## Riesgos y límites declarados
- El escritor en pequeño no es un LLM: prior identidad + hill-climbing
  es un análogo mecánico del bucle prior/feedback, no mide tokens ni kWh.
- La forma/reglas M se dan al escritor y al compilador; lo desconocido
  es B. En 2612.29121 tampoco hay ley que compilar: aquí medimos la
  frontera, no reproducimos HAR.
- Tiempo CPU en máquina compartida: se repite lo barato para estabilizar
  y se declara como proxy, no como energía.
- Mundo fácil para compilar (la especificación ES la ley): eso es
  justamente el lado de la frontera que se quiere medir.
