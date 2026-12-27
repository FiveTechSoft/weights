# Propuesta MCP (lateral consecuencia anti-colapso, 2026-12-27)

Uso real: validate_plan kind='lateral' por stdio, 17/17 válido antes
de medir (mcp_validate.json). Servidor del repo sin tocar.

Lo que el uso reveló y validate_plan no exige declarar:
1. Definición operativa de la métrica de colapso (aquí: códigos
   efectivos por agrupación voraz coseno >= 0,90 y rango efectivo):
   sin exigirla, «no colapsado» puede medirse a posteriori con la
   métrica que convenga.
2. Fuga de consecuencia en la evaluación: la sonda que evalúa brazos
   latentes se entrena con la clase; validate_plan debería exigir
   declarar qué supervisión entra en evaluación y que es igual para
   todos los brazos.
3. Parámetros de entrenamiento que no viajan (cabeza/predictor)
   frente a artefacto que viaja (E + sonda): exigir separar ambos
   en bytes, como ya se propuso para descripción vs materializado.
4. En laterales que prueban una idea externa (Roll-JEPA), exigir
   declarar qué parte es réplica y qué parte es solo idea transferida,
   con la referencia (arXiv:2612.37438) y cifras marcadas de autores.
