# Lateral: paridad escala/difusión wspx (2026-12-31)

Antonio el 2026-12-31: «trabaja en eso», tras reconocer que en
interfaz ya hay paridad con wspx pero no en escala ni difusión:
falta serving en vivo tipo vLLM, edición de tensores grandes sin
cargar todo en memoria y la op de ajuste cerrado para difusión
(foto animada). Este lateral construye la miniatura honesta de
ambas piezas en CPU, sin fingir GPU ni 1T parámetros.

Fuera de la cadena, sin tocar la ronda 187, ronda 187 intacta,
sin push, sin commit ni push, nada encolado, la cadena elige.
Licencia y procedencia primero: wspx (Apache-2.0) se lee como
referencia de interfaz; no se copia codigo ni se descargan pesos
de terceros, todo es reimplementacion propia. MCP real del repo
(engine/wsplang_mcp_server.py) por stdio con validate_plan
kind='lateral' antes de medir, mas server_info y round_status
de solo lectura: mcp. Checkpoint: results.json reanudable por
bloques (difusion, escala, vivo). Presupuesto de bytes: parche
<= 262144 bytes de codigo+docs; igual presupuesto para
controles. Riesgos: declarar paridad de escala real cuando solo
es miniatura CPU, encoder con estructura regalada que infla el
efecto, swap en vivo que mezcla versiones en una peticion,
edicion por trozos que corrompe bytes fuera de la rebanada.
Parada declarada: si el swap mezcla versiones o la edicion por
trozos toca bytes fuera de la rebanada, se declara parcial y no
se maquilla. Retorno y correccion: si una clausula no cruza,
volver al ultimo positivo, cambiar una cosa con puerta nueva
declarada antes y repetir sin mover esta puerta.

## Piezas del parche (parche/, espejo de rutas del repo)

1. Difusión: engine/fit_tensor_closed_form.py — op genérica de
   ajuste cerrado ridge de una rebanada de tensor convolucional
   (parches de activación -> residual objetivo, secuencial capa
   a capa, hacia la base), con placebo misma norma obligatorio
   y manifiesto con hashes. Es la op que el MCP confirmó que
   falta (`operacion de paso no permitida`).
2. Escala: engine/live_weight_serving.py — edición por trozos
   (streaming, memoria acotada) de un tensor grande en
   safetensors sin cargarlo entero, y servidor en vivo mínimo:
   peticiones pareadas antes/después, swap atómico de versión
   (una petición ve una sola versión), rollback byte-exacto.
3. Miniatura difusión: encoder visual pequeño CON estructura
   semántica declarada (la lección del lateral anime: en encoder
   aleatorio el efecto fue 3,28 %; en Wan lo hace un encoder
   entrenado). Foto suave -> dibujo, ajuste secuencial de seis
   tensores, decodificador intacto, sellado OOD.
4. tests/test_paridad_escala_wspx.py y docs/PARIDAD-ESCALA.md
   con huecos honestos (sin GPU, sin vLLM real, sin Wan).

## Puerta (declarada antes, no se mueve)

POSITIVO si todo: (a) validate_plan MCP ok antes de construir;
(b) difusión sellada: reducción de distancia de rasgos >= 50 %
en sellado OOD, superar global/revuelto/placebo misma norma/
constante en >= 20 puntos, solo seis tensores y rebanada actual,
decodificador byte-idéntico; (c) escala: tensor de >= 64 M
parámetros editado por trozos con pico de memoria extra
<= 64 MiB sobre la base del proceso, bytes fuera de la rebanada
byte-idénticos, rebanada igual al cálculo en memoria;
(d) vivo: >= 200 peticiones pareadas, ninguna mezcla versiones,
swap atómico, rollback byte-exacto, latencia p95 declarada;
(e) tests nuevos en verde y ruff limpio en ficheros nuevos;
(f) parche sin tocar ronda 187, tests hash ni workflows, y sin
data/nanowsp_key.npz. PARCIAL si falta una clausula de (b)-(e).
NEGATIVO si (b) y (c) fallan a la vez. Control revuelto y
constante obligatorios en difusión. Metrica secundaria: bytes
de parche <= 262144. Umbral de metrica secundaria declarado:
<= 262144 bytes.
