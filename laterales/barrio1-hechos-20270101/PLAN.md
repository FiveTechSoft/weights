# Barrio 1: hechos en tabla mínima + abstención (2027-01-01)

Lateral fuera de cadena; ronda 187 intacta; nada encolado; sin push ni commit.
Antonio: siguiente barrio tras barrio 0 positivo (ley verbal 100 % sellado).
Todo con MCP: validate_plan antes de medir, round_status consistente.

## Pieza
Hechos que no deducen (persona -> ciudad, persona -> verbo) se guardan en
tabla mínima; la ley del barrio 0 (terminaciones descubiertas de episodios)
compone la frase en combinaciones selladas nunca vistas:
"{Nombre} vive en {ciudad} y {verbo conjugado 3ª persona, tiempo}".
Fuera de tabla (nombre desconocido, o hecho ausente) el modelo se abstiene:
no inventa. Escalas 6/12/24 personas; bytes modelo (hechos + terminaciones)
frente a tabla de frases completas.

## Puerta declarada antes de medir
1. MCP validate_plan 17/17 y round_status consistente, siguiente 188.
2. Composición ley+hecho sellada >= 90 % en cada escala (combinaciones
   nombre x tiempo nunca vividas).
3. Abstención 100 % en desconocidos (nombres fuera de tabla y hechos
   ausentes); 0 invenciones.
4. Controles <= 20 %: hechos revueltos (ciudades barajadas), sitio
   aleatorio (verbos permutados), constante (misma ciudad siempre).
5. Tabla de frases memorizadas < 90 % en sellado.
6. Retención barrio 0 >= 90 % tras añadir hechos, sin reescribir la ley.
7. Bytes modelo < 50 % de la tabla de frases a 24 personas y ratio
   decreciente con la escala.
8. Staging directo push-barrio1-hechos-20270101/ verificado SHA-256,
   sin workflows ni data/nanowsp_key.npz. Sin push (padre).

## Controles, riesgos, parada
- Brazos: ley+hecho, revuelto, sitio aleatorio, constante, tabla memorizada.
- Procedencia: hechos dados como tabla (no deducen, declarado); terminaciones
  descubiertas de episodios; estructura de claves dada y cargada en bytes.
- Riesgo: mundo cerrado de nombres/ciudades; no es lenguaje abierto aún.
- Parada si no cruza: negativo honesto, retorno y corrección, puerta sin mover.
- Checkpoint: results.json y hashes para reanudar y reverificar.

Presupuesto de bytes a igual coste declarado; medida en retenido sellado
fuera de distribución (combinaciones nunca vistas); métrica secundaria:
bytes por persona al escalar, umbral ratio decreciente. Sin tocar la
ronda en curso ni la cadena.

## Retorno y corrección (v1 negativa honesta)
V1: sellado 100 %, abstención 100 %, controles <= 16,7 %, retención 100 %,
pero bytes modelo 53,6 % de la tabla a 24 personas frente a puerta < 50 %
— negativo, puerta sin mover. Diagnóstico: la tabla de hechos guarda
ciudad y verbo como texto repetido; no es mínima. Cambio único v2: tabla
mínima con índices (léxico compartido de ciudades y verbos, hecho =
nombre -> [índice ciudad, índice verbo]), misma ley y mismos controles.
Puerta v2 declarada antes de medir: sellado >= 90 % cada escala,
abstención 100 %, controles <= 20 %, tabla memorizada < 90 %, retención
>= 90 %, bytes < 50 % tabla a 24 y ratio decreciente. Checkpoint
results.json (v1) y results2.json (v2).

## Retorno y corrección 2 (v2 negativa honesta)
V2: índices peor (63,1 % a 24): cada ciudad y verbo es único, el léxico
no amortiza. Diagnóstico: un hecho único no comprime; la tabla mínima
paga al escalar con valores compartidos. Cambio único v3: escala a
6/24/48/96 personas reutilizando 24 ciudades y 24 verbos (nombres nuevos
generados), tabla mínima con índices, misma ley y controles. Puerta v3
declarada antes de medir: sellado >= 90 % cada escala, abstención 100 %,
controles <= 20 % a 96, tabla memorizada < 90 %, retención >= 90 %,
bytes < 50 % tabla a 96 y ratio decreciente. Checkpoint results3.json.
