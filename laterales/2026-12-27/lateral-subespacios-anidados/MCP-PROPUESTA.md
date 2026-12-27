# Propuesta MCP desde lateral-subespacios-anidados (2026-12-27)

Uso real: validate_plan kind='lateral' por stdio, 17/17 antes de
medir. Lo que el uso reveló y validate_plan no exige:

1. **Medida geométrica declarada al completo**: cuando la puerta es
   una medida de representación (contención, subsunción, rango),
   exigir representación exacta, centrado o no, dimensiones r/R,
   ponderación entre grupos y qué etiquetas salen de tablas
   elaboradas frente a valores ocultos. Sin eso, «contención ≥0,8»
   se puede fabricar eligiendo la representación tras ver cifras.
2. **Control de geometría, no solo de accuracy**: padre barajado y
   subespacio aleatorio de igual dimensión como controles
   obligatorios en puertas geométricas; constante/revuelto de
   accuracy no acotan una medida de subespacios.
3. **Sonda separada de la vida**: declarar tamaño y semilla de la
   sonda de medida y que no ajusta nada; una sonda grande puede
   parecer vida extra si no se declara.
4. **Coste CPU de la medida**: SVD/PCA por grupo y semilla domina
   el coste frente a la vida; declarar presupuesto CPU de la
   medida, no solo experiencias.
