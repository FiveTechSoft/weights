# Propuesta MCP (uso real, lateral invernadero perspectiva)

Uso: validate_plan kind='lateral' 17/17 sobre PLAN.md y
sobre PLAN-CORRECCION.md, mas server_info y round_status
de solo lectura (ronda 187, siguiente 188, consistente).

Friccion observada: la primera correccion no paso
validate_plan (15/17) porque «sin_push» y «nada_encolado»
estaban escritos sin las frases exactas que busca el
validador («sin commit ni push por el agente lateral»,
«nada encolado a la cadena; la cadena elige»), aunque el
significado estaba. Propuesta: que validate_plan acepte
tambien los tokens sueltos sin_push / nada_encolado o que
el mensaje de missing incluya la frase exacta esperada
(ya la incluye en needs; basta documentarla en la spec).
Sin cambios de codigo en este lateral.
