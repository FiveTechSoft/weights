# Revision del libro P0-P2 y todo lo corregible (2026-12-31)

**PARCIAL tras retorno y correccion, todo con MCP**
(`validate_plan` 17/17 antes de medir en los tres planes;
`check_program`/`compile_program`/`run_program` ok sobre
el `.wspl` principal; ronda 187 intacta, nada encolado,
sin push, repo intacto, parche solo en scratch).

Facil: la revision tenia razon en casi todo, y lo
corregible quedo corregido o medido. La impresion por
lotes ahora tiene forma dual exacta y rapida preparada;
el sudoku aprende la regla en cada alfabeto que se le
imprime, pero no en uno nunca visto; la memoria
acumulativa choca con un muro de capacidad medido; las
relaciones se componen interrogando en dos pasos, no en
un solo forward.

## Principal (puerta PLAN.md, no movida)

| Pieza | Resultado | Puerta |
|---|---|---|
| P0 dual float64 | rel <= 8,7e-11, predicciones identicas 100/100, Gram 900: 65.536 B vs 3.240.000 B, t M=3000 0,025 s vs 0,93 s | clausula float32 no cruza: rel 0,0129 (M=900) y 0,046 (M=3000) contra el primal float32 |
| P1 simbolos | A digitos 100%, B letras 0%, C cardinalidad 29%, D mayusculas 0%; revuelto/base 0%, constante 13% en A; I=2,78 | B y C no cruzan 80% |
| P2 acumulativa | primeras 100: 100% a 100, 29/22% a 500, 20/13% a 1000, 13/13% a 10.000, dos ordenes; base 2%, constante 10%, revuelto 0% | no cruza |

El primal float32 es el impreciso: inversion explicita
mal condicionada (cond(X) sudoku 1011, rango efectivo
13,0, singulares 26,26 a 0,026, error de reconstruccion
relativo 0,278). El modelo producido via MCP difiere del
primal con solve en rel 0,0071 y acierta igual 100%.

## Correccion (PLAN-CORRECCION.md)

- **C0 dual float64 interno + solve: cruza entero.**
  Rel contra referencia float64 <= 3,1e-9 en todo M,
  t M=3000 0,0027 s, predicciones identicas 100/100,
  error por asociacion medio 1,34 maximo 3,08, margen
  medio 0,82, ruido relativo 1% en delta y sigue 100%.
  Parche `imprint-dual.patch` para `nanowsp_runtime.py`
  y `nanowsp2_runtime.py` (dual + solve + float64 +
  docstring regularizado, no Moore-Penrose), verificado
  sobre copias en scratch: sudoku sellado A 100%, delta
  rel contra referencia 5,5e-9, NanoWSP2 smoke ok. No
  aplicado al repo: entra al cierre de la 187 si Antonio
  lo aprueba.
- **C1 impresion mixta 900 pares:** A=97 B=99 C=97, pero
  solape selladas C con impresion = 17, clausula solape
  0 no cruza. D mayusculas retenido 0%.
- **C2 reensayo conjunto:** primeras 100 orden1 57% a
  500, 38% a 1000, 13% a 10.000; orden2 54/33/14%.
  Rescata mucho, clausula 15% a 10.000 no cruza.
- **C3 composicion padre/abuelo:** abuelo sellado un
  forward 0% (15 cadenas), acierto sobre lo impreso
  100%, revuelto 6,7%, base 0%. Un delta lineal memoriza
  relaciones, no las compone de una vez. Desviacion
  declarada: personas ASCII imprimibles sin P/G/B/>
  (incluye '=' como persona), 30 cadenas.
- **C4 auditoria documental:** `CORRECCIONES-LIBRO.md`
  con cada afirmacion marcada verificada en repo,
  medida aqui o reportada sin verificar. Verificado en
  repo: runtime y spec 1.0.0, IMPLEMENTED_OPS 109,
  pyproject aun 0.8.3, dos servidores MCP, vector de
  conclusion corregido sellado 43->86 y 4->33 en README,
  TinyLlama v3 99->152 en README. No remedido aqui.

## Segunda correccion (PLAN-CORRECCION2.md)

- **C1 medicion corregida: cruza.** Selladas C
  regeneradas saltando impresos, mismo delta mixto:
  C=97% solape 0, media ABC 97,7%, revuelto 0%, I=2,75,
  determinismo identico. La regla se aprende por
  alfabeto impreso; alfabeto nunca impreso sigue 0%.
- **C3 dos pasos: cruza.** Interrogar padre y luego
  padre del padre con el mismo delta: abuelo sellado
  100%, paso1 100%, revuelto 6,7%. Composicion por
  iteracion modelo+arnes, no en un forward.
- **C2 eta=50 reensayo: no cruza la clausula.** Orden1
  primeras 100: 58% a 500, 43% a 1000, 29% a 2000,
  17% a 5000, 12% a 10.000 (muestra500 16,6%); orden2
  52/35/20/21/18%. Mejor que el principal casi en todo,
  pero 12% < 15% a 10.000 en orden1. Muro de capacidad
  de un delta 64 x 128 = 8192 parametros ante 10.000
  asociaciones aleatorias: corregible era la
  interferencia entre lotes (rescatada de 13% a 43% a
  1000), no la capacidad.

## Veredicto

PARCIAL segun las puertas declaradas: P0 corregido y
parche listo en scratch, P1 corregido con reimpresion
por alfabeto y limite de simbolo nuevo declarado, P2
muro medido con rescate parcial, composicion por
iteracion si y en un forward no, correcciones del libro
listas en `CORRECCIONES-LIBRO.md`. Siguiente sin encolar:
composicion en dos capas dentro del forward,
entrenamiento sintetico iterativo P4, aplicar el parche
dual al cierre de la 187.

Ficheros: PLAN.md, PLAN-CORRECCION.md,
PLAN-CORRECCION2.md, experiment.py, correction.py,
correction2.py, results.json, results-correccion.json,
results-correccion2.json, principal.wspl,
pairs-*.json, imprint-dual.patch, patched/,
CORRECCIONES-LIBRO.md, MCP-PROPUESTA.md,
mcp_evidence.json. CPU total aprox. 250 s.
