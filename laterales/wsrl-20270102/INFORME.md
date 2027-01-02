# WSRL Weight Space Reinforcement Learning (2027-01-02)

Lateral fuera de cadena, todo con MCP (`validate_plan` 17/17 antes de
medir y tras la correccion; `validate_syntax` PASS sobre `wsrl.wspl`;
`round_status` consistente, siguiente 188). Ronda 187 intacta, nada
encolado, sin push ni commit.

## Fuente: no verificada tal cual
- La imagen afirma: un LLM interpreta rollouts y edita los pesos
  directamente; en 32 de 40 entornos, WSRL a 16 episodios supera el
  mejor retorno de PPO y GRPO en 32 episodios (media, 5 semillas,
  escalas distintas por entorno). La imagen no nombra autores, LLM,
  paper ni codigo, y no aparece indexada en web (busquedas por el
  titulo, por la cifra 32/40 y por nombres de entornos propios de la
  figura, p. ej. "Regime switch" + "Delayed bit": sin resultado).
  Cifras = afirmacion del autor de la imagen, no replicadas.
- Ojo con la sigla: WSRL ya existia como Warm-start RL (Zhou et al.,
  2024, arXiv:2412.07762), otra cosa: preentrenar offline y afinar
  online sin guardar datos offline.
- Vecinos verificados que si apoyan la idea: "Sim-to-Real Policy
  Repair using Weight-Space Programming" (Raza et al., arXiv:2612.17806,
  dic 2026): un LLM repara politicas editando pesos desde pocos
  rollouts, supera al afinado PPO con igual presupuesto en 16/16
  ajustes simulados y hasta +79 % de exito en un Spot real. Y el
  aviso contrario: "Can Weight-Space Programming Replace GRPO for LLM
  Post-Training?" (Ding et al., arXiv:2612.25872): en post-entrenamiento
  de LLM, WSP repara formato/terminacion, no sustituye a GRPO en
  contenido. Lectura: editar pesos desde rollouts ahorra episodios
  cuando el fallo es estructural y localizable; no es magia general.

## Miniatura propia (una idea: interpretar y reescribir, no empujar)
Simil: el mecanico no empuja el coche mil veces a ciegas (gradiente);
mira como responde en pocas vueltas, deduce que la direccion esta
invertida o floja, y reescribe el tornillo exacto una vez.
40 entornos de control 2D, politica lineal de 10 pesos, dinamica oculta
por entorno (ganancia g con signo y escala desconocidos, a veces
invertida; amortiguacion y deriva desconocidas). Editor estructurado
sin LLM, declarado: lee 16 episodios de rollout, estima g y deriva por
regresion cerrada y escribe la ley de control / g en una sola edicion.
Gradiente REINFORCE con baseline: 32 episodios. Sellado: 200 inicios
nunca vividos por entorno, mismos para todos los brazos.
- V1 PARCIAL honesta: editor supera al gradiente en 32/40 y el retorno
  sellado medio pasa de -5,07 (inicial) a -0,50 (oraculo -0,46), pero
  el control revuelto mejora a -4,29 y rompe la puerta de controles:
  con transiciones barajadas, g estimada ~0 con signo al azar, y
  escribir con signo aleatorio arregla por casualidad la mitad de los
  entornos invertidos. Apostar no es interpretar.
- Retorno y correccion, un cambio: el editor se abstiene si el ajuste
  no explica los rollouts (R2 < 0,5; real 0,98-1,00, barajado ~0,00).
  Misma puerta sin mover. MCP 17/17 otra vez.
- V2 POSITIVA: editor a 16 episodios supera al gradiente a 32 en
  **32/40 entornos** (puerta >= 24), retorno sellado medio **-0,50**
  frente a inicial -5,07, gradiente32 -5,09, gradiente16 -5,08,
  revuelto -5,07 (= inicial, se abstiene), placebo igual norma -4,84,
  constante -5,07, oraculo con g verdadera -0,46.
- Donde gana, honesto: en los 26 entornos con g invertida gana 26/26
  (la politica inicial es catastrofica y el gradiente no logra dar la
  vuelta al signo en 32 episodios); en los 14 con g normal gana 6/14,
  ahi inicial y gradiente ya van bien y el editor solo iguala al
  oraculo. La ventaja es reparar fallo estructural, no afinar lo sano.
- Bytes: 10 pesos editados (int8); estructura dada declarada 48 B
  (ley de control, estimador, umbral de abstencion). g y deriva se
  descubren viviendo rollouts; nadie los escribe en el editor.

## Limites
Editor estructurado en arnes Python, no un LLM interpretando: prueba
que interpretar rollouts + edicion cerrada ahorra episodios cuando la
estructura casa con el mundo, no que un LLM lo haga en 40 entornos.
Gradiente en miniatura no es PPO/GRPO; entornos lineales no son
CartPole ni MuJoCo; el .wspl declara y protege, no interpreta.
Siguiente candidato con puerta, sin encolar: editor que elige entre
varias estructuras candidatas (signo, escala, retardo, saturacion)
segun que explica los rollouts, sellado contra revuelto y placebo; y
la misma miniatura con politica MLP editando solo la ultima capa.

Staging: push-wsrl-20270102/ (laterales/wsrl-20270102/), verificado
SHA-256, sin push.
