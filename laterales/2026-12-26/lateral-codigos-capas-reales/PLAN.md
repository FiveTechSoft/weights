# PLAN — Códigos elaborados por capas en un modelo real pequeño (2026-12-26)

Lateral fuera de la cadena, aprobada por Antonio («Ok, adelante con las
tres»). Cadena y ronda 187 intactas, sin commit ni push, repo weights
intacto. Scratch: este directorio. Puerta declarada aquí ANTES de medir
y validada con el MCP real (`validate_plan kind='lateral'` por stdio);
también se ejercitan `model_summary` y `model_diff` del MCP sobre el
modelo real. Servidor no tocado; propuesta de mejora en
`MCP-PROPUESTA.md`.

## Pregunta

En llama.cpp el camino de cómputo está escrito y el de significado solo
vive en los pesos. Nuestro organismo elabora el símbolo viviendo
agrupando lo intercambiable en contexto (99,8%, 113 B). ¿En un LLM real
pequeño (Qwen2.5-0.5B local, 24 capas, hidden 896, sin descargar nada,
solo lectura/inferencia CPU) los alias convergen al subir capas, como
elaboró nuestro organismo, o ya vienen convergidos en el embedding
(el diccionario) y las capas añaden poco?

## Alias sin trampas (sin circularidad)

Alias definidos por sinonimia humana/diccionario, escritos a mano en
este plan, SIN mirar activaciones ni salidas del modelo: 12 grupos × 3
adjetivos ingleses sinónimos:

big/large/huge · small/tiny/little · fast/quick/rapid ·
happy/glad/joyful · sad/unhappy/gloomy · smart/clever/intelligent ·
strong/powerful/mighty · beautiful/pretty/lovely ·
difficult/hard/tough · easy/simple/effortless ·
rich/wealthy/affluent · bright/shining/radiant

Contextos: 6 prefijos neutros escritos a mano («He described it as»,
«It seemed», «The situation became», «Everyone agreed it was»,
«She called the experience», «The report described the outcome as»),
36 palabras × 6 prefijos = 216 secuencias cortas. Ningún contexto se
usó para definir los alias; todos son held-out respecto a la
definición. Representación: hidden state en la última posición del
token objetivo (si la palabra se parte en subtokens, último subtoken;
se declara el conteo), por capa: embedding (0) y bloques 1..24.

## Métrica primaria (declarada antes)

Recuperación 12-vías de vecino alias: para cada consulta (palabra w,
prefijo p) y cada prefijo candidato p'≠p, el conjunto candidato tiene
una ocurrencia por grupo, todas en el mismo prefijo p' (contexto
emparejado; la palabra candidata rota determinísticamente por p', y en
el grupo propio se excluye w). Vecino más cercano por coseno; acierto
si el vecino es del grupo de w. Azar 1/12 = 8,3%. 216×5 = 1080
ensayos por capa.

Centrado por prefijo (primaria): a cada representación se le resta la
media de las 36 palabras en su prefijo, por capa, para quitar el
efecto principal del contexto — el equivalente a agrupar lo
intercambiable *en* contexto de nuestro organismo. La métrica cruda
(sin centrar) se reporta como secundaria con la misma puerta, sin
gobernar el veredicto.

Curva por capa completa (0..24), no un punto. «Capa baja» = embedding
(0). «Capa alta» = media de accuracy de las capas 20..24.
Métrica secundaria con umbral declarado: brecha de similitud coseno
alias − no-alias (parejas en prefijos distintos) por capa; umbral
secundario ≥ 0,10 en capa alta y mayor que en embedding (se reporta
contra ese umbral, no gobierna el veredicto).
Checkpoint: `results.json` con la curva por capa de todos los brazos
es el checkpoint de la medida; si el proceso muere, se reanuda
re-ejecutando `experiment.py` entero (determinista, minutos) y el
checkpoint debe reproducirse cifra a cifra.

## Brazos y controles

- Real: Qwen2.5-0.5B tal cual, CPU, float32, sin entrenar.
- Forma sin contenido: misma arquitectura con pesos aleatorios
  (semilla declarada 0), mismas secuencias. Si la convergencia crece
  igual ahí, es forma/arquitectura, no contenido aprendido.
- Constante: predecir siempre el grupo 0 (8,3% por construcción).
- Revuelto: etiquetas de grupo barajadas con semilla declarada sobre
  las representaciones reales; no debe cruzar.
- Pieza apagada: repetir la medición de la capa embedding con el
  mismo código debe reproducir la base cifra a cifra (determinismo);
  y `model_diff` del MCP del modelo contra sí mismo debe dar
  diferencia cero.
- No-alias emparejados: los 11 candidatos de otros grupos en el mismo
  prefijo son el contraste emparejado por contexto; longitud de
  palabra no emparejada (declarado como límite).

## Bytes

No se destila artefacto viajero en esta lateral: se mide convergencia,
no se construye código. Si se contara la tabla de asignación
palabra→código de los 36 alias serían 36 B, pero sin centroides no es
un artefacto usable; se declara así y la cláusula de bytes ≤4096 se
aplica a esa tabla nominal solo como referencia, no como logro.

## Puerta literal (antes de medir)

POSITIVO si todo:
1. Accuracy primaria capa alta (media 20..24) ≥ 90%.
2. Capa alta − embedding ≥ 20 puntos.
3. Capa alta real − capa alta pesos aleatorios ≥ 30 puntos.
4. Constante ≤ 10% y revuelto ≤ 15%.
5. Pieza apagada reproduce la base cifra a cifra.
6. Tabla nominal de asignación ≤ 4096 B (36 B).

PARCIAL si controles limpios (4,5) y (alta ≥ 90% con crecimiento
< 20 puntos: el símbolo ya venía en el diccionario) o (crecimiento
≥ 20 puntos con alta entre 70% y 90%).
NEGATIVO en cualquier otro caso. La puerta no se mueve tras medir;
incidentes declarados.

## Presupuesto y riesgos

CPU: 216 secuencias cortas × 2 modelos (real + aleatorio), minutos.
Riesgos: polisemia de algunos alias (hard, bright, tough), prefijos
que no encajan igual con todos los adjetivos, embedding ya convergido
por entrenamiento (eso es un resultado, no un fallo), un solo modelo
pequeño. Parada: si el modelo no carga en CPU o las secuencias no
tokenizan como se declara, se declara el incidente y no se sustituye
el mundo en silencio. Nada encolado en la cadena; siguiente pieza solo
propuesta en el informe.
