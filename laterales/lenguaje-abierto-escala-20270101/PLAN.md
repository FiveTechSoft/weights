# Plan: lenguaje abierto y escala hacia TinyLlama sintético (2027-01-01)

Lateral fuera de cadena; ronda 187 intacta; nada encolado; sin push ni commit.
Antonio: planificar e implementar lenguaje abierto y escala, todo con MCP.
Destino: nanoWSP/TinyLlama sintético, no destilado ni copiado, sin
entrenamiento con hardware caro. Editar TinyLlama ya se puede; construirlo
general desde cero todavía no: faltan lenguaje abierto y escala.

## Plan por barrios, cada uno con puerta antes de crecer
- Barrio 0, leyes en bytes: morfología y concordancia descubiertas de
  episodios, compuestas en casos nunca vistos. Puerta: sellado >= 90 %,
  revuelto y sitio aleatorio <= 20 %, tabla memorizada < 90 % en sellado.
  ESTA PIEZA implementa y prueba el barrio 0 y el arranque de escala.
- Barrio 1, hechos en tablas mínimas: hechos que no deducen se guardan en
  tabla mínima con abstención fuera de tabla. Puerta: composición
  ley+hecho >= 90 % sellado y abstención 100 % en desconocidos.
- Barrio 2, composición entre barrios: lookup tipado estilo Vorpal entre
  bancos (sujeto-verbo-objeto, preguntas, negación). Puerta: frases
  selladas con combinaciones nunca vistas >= 90 %, retención >= 90 %.
- Barrio 3, escala repitiendo el patrón: más verbos, nombres y dominios;
  bytes por capacidad decrecientes frente a tabla que crece lineal.
  Puerta: a 10x vocabulario, bytes del modelo < 25 % de la tabla y
  sellado >= 90 % sin reescribir barrios anteriores.
- Barrio 4, generación abierta: frases nuevas con rechazo fuera de mundo
  y juicio ciego. Puerta: solo se declara lenguaje abierto si supera
  juicio ciego y sellado; si no, negativo honesto y retorno y corrección.
Ningún barrio se encola en la cadena; cada uno entra solo si Antonio lo
lanza, con su puerta declarada antes de medir.

## Primera pieza (barrio 0 + escala inicial)
- Ley verbal española regular (-ar/-er/-ir, 6 personas, presente y
  pretérito): el aprendiz solo ve episodios (infinitivo, persona, tiempo,
  forma) de un subconjunto; descubre la terminación por clave tipada
  (conjugación, persona, tiempo) y compone raíz + terminación en
  combinaciones selladas nunca vistas. No conoce la tabla de terminaciones.
- Segundo barrio: concordancia adjetivo (género x número) con nombres y
  adjetivos en combinaciones selladas; retención del barrio verbal.
- Escala: 3, 6, 12 y 24 verbos; bytes del modelo (JSON compacto: claves
  de terminación + léxico de raíces) frente a tabla de todas las formas.
- Procedencia declarada: estructura de claves tipadas dada por el
  diseñador y cargada en bytes; terminaciones descubiertas de episodios.
  Corpus de verbos regulares reales en español, formas generadas por la
  regla regular declarada; verbos irregulares fuera de alcance declarado.

## Puerta declarada antes de medir
1. MCP validate_plan 17/17 y round_status consistente.
2. Exactitud sellada verbal >= 90 % en combinaciones nunca vistas.
3. Control revuelto (terminaciones barajadas) y control de sitio
   aleatorio (claves permutadas) <= 20 %; constante sin-cambio <= 20 %.
4. Tabla memorizada (solo formas vividas) < 90 % en sellado.
5. Barrio adjetivo sellado >= 90 % y retención verbal >= 90 % tras
   añadirlo, sin reescribir el banco verbal.
6. Escala: a 24 verbos, bytes del modelo < 50 % de la tabla completa y
   sellado >= 90 % en cada escala.
7. Staging directo push-lenguaje-abierto-escala-20270101/ verificado
   SHA-256, sin workflows ni data/nanowsp_key.npz. Sin push (padre).

## Controles y brazos
- Brazos: (a) ley tipada compuesta, (b) revuelto, (c) sitio aleatorio,
  (d) tabla memorizada, (e) constante sin-cambio, (f) azar declarado.
- Presupuesto de bytes a igual coste declarado; medida en retenido
  sellado nunca visto; métrica secundaria: bytes por verbo al escalar.
- Riesgos: estructura dada infla; se declara y se carga en bytes.
  Verbos regulares solamente; miniatura de ley, no LLM general.
- Parada si no cruza: negativo honesto, retorno y corrección.
- Sin tocar ronda ni cadena: 187 intacta, nada encolado.
- Checkpoint: results.json y hashes permiten reanudar y reverificar.

## Retorno y corrección (v1 negativa honesta)
V1: sellado 100 % a 6/12/24 verbos, pero 0 % a 3 verbos frente a puerta
90 % en cada escala — negativo, puerta sin mover. Diagnóstico: con 1
verbo por conjugación, cada clave tipada tiene una sola combinación;
si se sella, nunca se vivió y el modelo se abstiene. Barrio mínimo
viable: 2 verbos por conjugación para cobertura de claves.
Cambio único v2: escala 6/12/24/48 verbos regulares (16 por conjugación),
misma ley, mismos controles revuelto/sitio aleatorio/constante/tabla.
Puerta v2 declarada antes de medir: sellado >= 90 % en cada escala,
controles <= 20 %, tabla < 90 %, adjetivo >= 90 %, retención >= 90 %,
bytes modelo < 50 % tabla a 48 y ratio decreciente con la escala.
Checkpoint results.json (v1) y results2.json (v2).
