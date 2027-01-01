# Barrio 1: hechos en tabla mínima + abstención (2027-01-01)

**POSITIVO tras retorno y corrección, todo con MCP** (`validate_plan`
17/17 antes de medir y tras cada corrección; `round_status` consistente,
siguiente 188; ronda 187 intacta, nada encolado, sin push ni commit).

## Pieza
Hechos que no deducen (persona -> ciudad, persona -> verbo) en tabla
mínima; la ley del barrio 0 compone la frase en combinaciones selladas
nunca vistas: "{Nombre} vive en {ciudad} y {verbo conjugado}".
Fuera de tabla se abstiene: no inventa.

- V1 negativa honesta: sellado 100 %, abstención 100 %, pero bytes
  53,6 % de la tabla de frases a 24 personas frente a puerta < 50 %.
- V2 negativa honesta: índices peor (63,1 %): cada ciudad/verbo único,
  el léxico no amortiza. Un hecho único no comprime.
- V3 positiva, puerta declarada antes de medir: escala a 96 personas
  reutilizando 24 ciudades y 24 verbos. Sellado **100 %** en
  6/24/48/96 combinaciones nunca vistas; abstención **100 %** en
  desconocidos; revuelto 3,1 %, sitio aleatorio 6,3 %, constante
  4,2 %, tabla memorizada 0 %; retención barrio 0 100 %.
- Bytes: ratio modelo/tabla 95,3 % -> 63,1 % -> 43,4 % -> **33,8 %**
  a 96 personas. La tabla mínima paga al escalar con valores compartidos.

## Límites honestos
Mundo cerrado de nombres/ciudades; nombres generados al escalar; hechos
dados en tabla declarada (no deducen); terminaciones descubiertas de
episodios; estructura de claves dada y cargada en bytes. No es lenguaje
abierto todavía: faltan barrios 2-4. Siguiente con puerta, sin encolar:
barrio 2, composición entre barrios (sujeto-verbo-objeto, preguntas,
negación).

Staging: `push-barrio1-hechos-20270101/`, trozo único, SHA-256
verificado, sin workflows ni `data/nanowsp_key.npz`.
