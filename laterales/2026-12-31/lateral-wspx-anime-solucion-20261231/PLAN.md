# Plan lateral: solucionar la réplica wspx foto animada (2026-12-31)

Lateral fuera de cadena, ronda 187 intacta, nada encolado, sin push.
Todo con MCP: validate_plan antes de medir; check_program sobre el
programa .wspl con la op nueva usando el parche en scratch.

## Diagnóstico previo
La miniatura anterior fue NEGATIVA (3,28 % frente a puerta 50 %)
porque el encoder era aleatorio: sin semántica aprendida, «dibujo»
no es una dirección alcanzable. En Wan el encoder VAE está
entrenado. Solución en dos piezas:
1. Implementar la op genérica `fit_tensor_closed_form` (parche en
   scratch, no aplicado al repo): ajuste ridge cerrado de una
   rebanada de tensor convolucional hacia activaciones objetivo,
   regularizado hacia la base, con placebo de misma norma y
   manifiesto con hashes.
2. Probarla en un VAE pequeño entrenado (entrenamiento estándar
   como oráculo, CPU, escenas sintéticas foto/dibujo pareadas):
   congelar el decodificador, editar solo tensores conv del
   encoder en secuencia, como wspx hizo con las gafas de Wan.

## Puerta declarada antes de medir
Sellado: 60 escenas nunca vistas (posiciones/colores/formas nuevas
en combinación), foto de entrada, dibujo pareado como verdad.
- Reducción de distancia de salida al dibujo >= 50 % frente a base.
- Superar en >= 20 puntos a cada control: global (solo estadística),
  revuelto local, placebo misma norma, constante misma norma.
- Contenido: centroide de la forma en salida a <= 1,5 px del dibujo.
- Solo cambian los tensores conv del encoder declarados;
  decodificador byte-idéntico (hash).
- Lambda elegida solo en dev, nunca en sellado.
- Determinismo: repetir da cifras idénticas.

## Retorno y corrección
Si la principal no cruza, volver al último positivo, cambiar UNA
cosa con puerta declarada antes, repetir. La puerta no se mueve.
Veredicto honesto: positivo/parcial/negativo sin maquillar.

## Límites declarados
Mundo sintético dado por mí (posterizado/contorno = estructura
regalada), VAE diminuto CPU, sin Wan ni GPU: demuestra el
mecanismo y la op, no el efecto anime real a escala.

## Presupuesto, riesgos y parada
- Bytes: contar bytes editados fp16 de los tensores conv del
  encoder; brazos de control a igual coste en bytes y norma.
- Riesgos: el VAE diminuto puede no separar estilo/contenido;
  el ajuste puede colapsar el latente; posterizado regalado puede
  inflar el efecto. Declarados antes de medir.
- Sin tocar la cadena: no se toca la ronda 187 en curso ni la
  cadena; parche solo en scratch, repo intacto.
- Retenido OOD: sellado fuera de distribución (combinaciones
  nuevas de forma/color/posición), nunca usado para lambda.
- Checkpoint: guardar checkpoint del VAE entrenado y reanudación
  determinista con semilla fija; resultados en results.json.
- Métrica secundaria: distancia latente foto->dibujo y error de
  reconstrucción del dibujo; umbral secundario: reconstrucción
  del dibujo no empeora más de 10 % frente a base.
- Parada: máximo tres intentos con retorno y corrección; si no
  cruza, veredicto negativo honesto y candidato con puerta.
Presupuesto de bytes: bytes editados fp16 contados y declarados,
controles a igual coste; artefacto <= 65536 bytes.
