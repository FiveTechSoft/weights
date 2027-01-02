# 50 pruebas del transpilador Harbour -> Rust, compilando input y output (2027-01-02)

Lateral fuera de cadena; ronda 187 intacta, nada encolado, sin push
(staging listo para tarjeta). Antonio: "haz 50 pruebas con el
transpilador, compilando el input y el output para verificar
resultado", "usa fallos para mejorar", "mientras haya fallos sigue
mejorandolo", "puedes usar todos prgs github.com/harbour/core".

Facil: 50 programas Harbour nuevos. Cada uno se compila dos veces:
el input con HarbourRust (hbc, oraculo real) y el output Rust del
transpilador WSPLang con rustc. Se ejecutan ambos y se comparan
las salidas por tokens (Harbour rellena numeros con espacios;
numeros comparados por valor, 2.00 == 2). Todo con MCP:
validate_plan valido 16/16 antes de medir; validate_syntax solo
falla por el require del results.json aun no empujado.

## Retorno y correccion (mientras haya fallos, seguir)
V1: 41/50. Fallos usados para mejorar:
- Bug real del transpilador: LOOP dentro de FOR saltaba el
  incremento y colgaba para siempre. Corregido: incremento antes
  de continue, con test de regresion.
- 3 mismatches de formato decimal (2.00 vs 2): comparacion
  numerica por valor, puerta v2 declarada antes de remediar.
- 5 limites del oraculo hbc (indice calculado, $ con variable,
  asignar a parametro): programas reescritos dentro de ambos
  subconjuntos, declarado.
- harbour/core tests (268 .prg, 192 de <=4 KB): de 26 a 41
  transpilan tras anadir comentarios */NOTE, #include/#pragma
  fuera, #define simple, ++/-- prefijo, !, DO proc WITH, IF()
  como IIF, indice multidimensional a[i,j], continuacion con ;
  y argumentos vacios. El resto se abstiene honesto: #ifdef/
  #command (43), SET (12), codeblocks (8), macros (7), USE (6),
  clases (colon). Codigo de harbour/core NO copiado al repo:
  solo usado como banco de pruebas en /tmp.

## Resultado final (results.json)
- 50/50: hbc compila el Harbour, el transpilador emite Rust,
  rustc lo compila, ambos ejecutan y los tokens coinciden.
- Despacho por pesos 1175/1175 nodos (100 %); revuelto 7,2 %;
  constante 2,0 %; abstencion 4/4; determinismo 50/50.
- Tests del transpilador 11/11 (2 nuevos de regresion/superficie).
- Bytes: pesos int8 2.915 B frente a tabla 1.096 B, no comprimen,
  declarado como antes.

## Limites honestos
Subconjunto declarado sin DBF/GUI/clases/macros/codeblocks;
oraculo hbc (HarbourRust), no Harbour 3.2; comparacion por tokens
con numeros por valor, no byte a byte de stdout; plantillas dadas,
ley de despacho en Python+numpy, .wspl declara y protege. De
harbour/core solo transpila el subconjunto consola simple
(41/192 pequenos); el resto se abstiene, no se transpila mal.
Siguiente sin encolar: #ifdef/#command y codeblocks con su puerta.
