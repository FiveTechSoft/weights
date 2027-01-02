# Plan lateral: WSRL Weight Space Reinforcement Learning (2027-01-02)

Lateral fuera de cadena; ronda 187 intacta; nada encolado; sin push ni commit.
Antonio trae imagen: en RL clasico (PPO, GRPO) el aprendiz estima ventajas
del rollout y da pasos de gradiente sobre los pesos; en WSRL un LLM
interpreta los rollouts y edita los pesos de la red directamente.
Afirmacion de la imagen: en 32 de 40 entornos, WSRL a 16 episodios supera
el mejor retorno que PPO y GRPO alcanzan en 32 episodios (media, 5 semillas).
Todo con MCP. Fuente a verificar en web; no copiar codigo ni pesos ajenos;
miniatura propia desde la idea, sin LLM editor (editor estructurado declarado).

## Diseno (miniatura propia, una sola idea)
Simil: el mecanico no empuja el coche mil veces a ciegas (gradiente);
mira como responde el coche en pocas vueltas, deduce que la direccion
esta invertida o floja, y reescribe el tornillo exacto una vez.
- 40 entornos miniatura de control 2D: masa puntual, estado
  (posicion - objetivo, velocidad, 1), politica lineal a = W s recortada,
  W de 2x5 = 10 pesos (con sesgo constante). Dinamica oculta por entorno: ganancia de actuacion
  g (signo y escala desconocidos, a veces invertida), amortiguacion y
  deriva constantes desconocidas. El aprendiz no conoce g ni la deriva.
- Presupuesto como la imagen: editor 16 episodios de rollout;
  gradiente (REINFORCE con baseline, primo honesto de PPO/GRPO en
  miniatura) 32 episodios. Episodio = 40 pasos, inicios aleatorios.
- Editor WSRL-like estructurado (sin LLM, declarado): lee los rollouts
  (o, a, r, o'), estima g y deriva por regresion cerrada sobre las
  transiciones vividas, y escribe W = ley de control cerrada / g en una
  sola edicion directa de los 10 pesos. Sin gradiente, sin ventajas.
- Procedencia declarada y cargada en bytes: forma de la ley de control,
  estructura del estimador y ganancias deseadas son dadas por el
  disenador; g, deriva y amortiguacion se descubren viviendo rollouts,
  nadie los escribe en el editor. Esto NO prueba que un LLM lo haga:
  prueba que interpretar rollouts + edicion cerrada ahorra episodios
  frente a gradiente cuando la estructura casa con el mundo.
- Evaluacion sellada: 200 inicios nunca vividos por entorno, retorno
  medio = -distancia media al objetivo - coste de accion; mismos
  inicios sellados para todos los brazos.

## Puerta declarada antes de medir
1. MCP validate_plan 17/17 y round_status consistente antes de medir;
   validate_syntax PASS sobre wsrl.wspl.
2. Muestra: el editor a 16 episodios supera al gradiente a 32 episodios
   en retorno sellado en >= 24 de 40 entornos (60 %; la imagen dice
   32/40 = 80 % con LLM, aqui sin LLM y con estructura dada).
3. Retorno sellado medio del editor >= 2x mejor (menos negativo) que el
   de la politica inicial sin editar, y >= retorno del gradiente a 32.
4. Controles cerca de no aprender: revuelto (transiciones barajadas al
   estimar g), placebo de igual norma (edicion aleatoria con la misma
   norma que la del editor) y constante sin-cambio no superan a la
   politica inicial en retorno sellado medio mas de un 5 %.
5. Bytes: declarar bytes de pesos editados y de estructura dada;
   medida en retenido sellado nunca visto, nunca en lo vivido.
6. Staging directo push-wsrl-20270102/ verificado SHA-256, sin workflows
   ni data/nanowsp_key.npz. Sin push (lo lanza el padre).

## Controles y brazos
- Brazos: (a) editor interpretativo 16 episodios, (b) gradiente
  REINFORCE 32 episodios, (c) gradiente 16 episodios (igual presupuesto),
  (d) revuelto, (e) placebo igual norma, (f) constante sin-cambio,
  (g) oraculo con g verdadera (techo, solo referencia).
- Metrica secundaria: episodios hasta igualar el retorno sellado del
  editor; umbral de metrica secundaria declarado: el gradiente necesita
  >= 2x los episodios del editor (32 frente a 16) o no lo iguala.
- Riesgos: editor estructurado no es un LLM; si la estructura dada casa
  demasiado, el resultado es casi tautologico y se dira; gradiente en
  miniatura no es PPO/GRPO de verdad; entornos lineales simples no son
  CartPole ni MuJoCo. La fuente de la imagen puede no estar indexada:
  si no aparece paper/codigo, se declara no verificada y las cifras
  32/40 quedan como afirmacion del autor de la imagen.
- Parada si no cruza: negativo honesto, retorno y correccion con un
  solo cambio y la misma puerta, sin moverla.
- Sin tocar ronda ni cadena: 187 intacta, nada encolado.
- Checkpoint: results.json y hashes permiten reanudar y reverificar.

## Retorno y correccion (v1 parcial honesta)
V1: el editor a 16 episodios supera al gradiente a 32 en 32/40 entornos
y el retorno sellado medio pasa de -5,07 (inicial) a -0,50 (editor,
oraculo -0,46), pero la puerta de controles falla: el revuelto mejora
a -4,29. Diagnostico: barajar transiciones deja g estimada casi cero
con signo al azar, y escribir W0/g con signo aleatorio arregla por
casualidad la mitad de los entornos invertidos; no interpreta nada,
apuesta. La regresion real explica R2 0,98-1,00 y la barajada R2 ~0,00.
Cambio unico: el editor se abstiene (no edita, rollback) si el ajuste
de los rollouts no explica, R2 < 0,5; interpretar exige evidencia.
Misma puerta principal sin mover: >= 24/40, retorno editor >= mitad
del inicial y >= gradiente a 32, controles sin mejorar mas de un 5 %.
Checkpoint results2.json (miniatura2.py).
