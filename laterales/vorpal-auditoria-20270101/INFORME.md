# Auditoría en miniatura de Vorpal (2027-01-01)

Lateral fuera de cadena, todo con MCP (`validate_plan` 17/17 antes de
medir y tras la corrección; `round_status` consistente, siguiente 188).
Ronda 187 intacta, nada encolado, sin push ni commit.

## Auditoría estática (sin ejecutar código ajeno)
- ninachaubal/vorpal, commit `5430f81`, 1 commit, Apache-2.0 código y
  pesos; tokenizador bigcode/starcoder2-3b bajo OpenRAIL-M.
- Declarado por el autor: pesos compilados analíticamente, sin gradiente
  ni datos ni copia de preentrenados; v5.5 176,15 M parámetros, 33,70 M
  no nulos; forward denso sin eval/regex/ramas por token, con tests AST
  de pureza y forense estática en el repo (no ejecutados por nosotros).
- Diseño: bus residual tipado 28 bancos x 64, atención como búsqueda
  condicional con null-sinks, capas en bucle como pasos, MoE disperso
  como instrucciones, right-sizing algebraico 6,37 B -> 176 M.
- Cifras del autor, sin replicación nuestra: formal 50-100 %,
  abierto débil (GSM8K 6,5 %, MATH-500 4,0 %, AIME 0 %); BBH 27 tareas
  57,4 % y otras celdas v5.5 arrastradas de v5.0 sin re-ejecutar.
- Lectura: ley compilada que generaliza en dominios formales con
  semántica limpia; cobertura, no ley, en lenguaje abierto.

## Miniatura propia (una idea: banco tipado + búsqueda condicional)
Símil: dos cajones con etiqueta —uno guarda cuánto desplaza cada a,
otro qué vale cada b— y la búsqueda compone ambos; la tabla memorizada
solo guarda pares ya vistos y no compone nada nuevo.
- V1 banco aditivo ridge 33x16: NEGATIVA honesta, sellado 2,1 %
  frente a puerta 90 % (sumar bancos no compone desplazamiento cíclico).
- Retorno y corrección, un cambio: lookup tipado + desplazamiento
  compuestos, 32 B por dominio, estructura dada cargada en bytes,
  coeficientes descubiertos de 64 episodios vividos.
- V2 POSITIVA: sellado dominio 1 100 % (192 pares nunca vistos),
  revuelto 7,3 %, sitio aleatorio 6,3 %, constante 7,3 %, azar 6,25 %,
  tabla memorizada 7,3 % en sellado, dominio 2 sellado 100 % en su
  banco y retención dominio 1 100 %.

## Límites
Miniatura formal con estructura de composición dada; no es un LLM ni
prueba las cifras de Vorpal. Lo que sí muestra: la composición de
lookups tipados generaliza donde la cobertura memorizada no, y el
sitio importa (banco equivocado = azar). Siguiente candidato con
puerta, sin encolar: composición de dos pasos en bucle (carry) en
nanoWSP sellado contra tabla de igual tamaño.

Staging: push-vorpal-auditoria-20270101/ (laterales/vorpal-auditoria-20270101/).
