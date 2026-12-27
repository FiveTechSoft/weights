# Propuesta MCP desde lateral-dos-bloques-nivel2 (2026-12-27)

Uso real: validate_plan kind='lateral' por stdio, 17/17 antes de
medir. Lo que el uso reveló y validate_plan no exige:

1. **Ablación de orden/posición en mundos asimétricos**: cuando la
   ley declarada es asimétrica, exigir brazo de orden intercambiado
   contra verdad original e intercambiada (o justificar por qué el
   orden no puede cargar símbolo). Ayer el mundo simétrico ocultó
   que la posición era fontanería; hoy cargó.
2. **Supresión por token en formas compiladas**: declarar en qué
   posiciones dispara cada pieza escrita y qué la suprime fuera;
   nuestro MLP1 disparando en QUERY contaminó el residual y solo lo
   cazó una sonda de etapa, no el plan.
3. **Bytes materializados por bloque/piso**: exigir coste
   materializado separado por bloque cuando se apilan, para ver si
   crece lineal o se amortiza (aquí 3.811 B dos bloques frente a
   1.578 B uno).
4. **Incidente de contención**: declarar presupuesto CPU y qué pasa
   si laterales paralelas comparten máquina (primer run matado sin
   ver cifras); un campo de checkpoint por semilla habría salvado el
   run.
