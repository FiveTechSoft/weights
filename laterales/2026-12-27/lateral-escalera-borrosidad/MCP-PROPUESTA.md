# Propuesta MCP desde lateral-escalera-borrosidad (2026-12-27)

Uso real: `validate_plan kind='lateral'` por stdio sobre `PLAN.md`
antes de medir, 17/17 tras corregir la frase de la métrica secundaria
(ver abajo). Servidor no tocado.

Lo que el uso reveló:

1. El check `metrica_secundaria` es por palabras clave literales
   («metrica secundaria», «dolores <=»): el plan declaró el umbral como
   «dolores de C <= 15/100» y «metrica_secundaria» con guion bajo y no
   contó, aunque el umbral estaba declarado. Propuesta: aceptar
   variantes con guion bajo y «dolores» seguido de cualquier texto corto
   antes del comparador, o normalizar guiones bajos a espacios antes de
   buscar palabras clave en todos los checks.
2. `validate_plan` no exige declarar el techo oráculo cuando el mundo
   es estocástico ni el mínimo por semilla en optimización no convexa:
   ambos se declararon a mano por herencia de laterales anteriores.
   Propuesta: perfil opt-in `escalera`/`borrosidad` que exija curva por
   niveles (no un punto), techo oráculo por nivel, ablación sin
   contexto y sin nivel anterior, bytes por nivel y mínimo por semilla.
3. Tampoco exige declarar el coste CPU estimado cuando se reutiliza
   inferencia fuerte: esta lateral costó 1414 s por contención en
   paralelo. Propuesta: campo opcional de presupuesto CPU en el plan
   lateral y aviso si la estimación supera, p. ej., 20 minutos.
