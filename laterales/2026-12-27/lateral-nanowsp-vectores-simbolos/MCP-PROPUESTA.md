# Propuesta de mejora del MCP (lateral nanowsp vectores+símbolos)

Uso real: validate_plan kind='lateral' por stdio, 17/17 válido.
Lo que el uso reveló y validate_plan no exige declarar:

1. Componente con peso cero: en una mezcla, la validación puede dar
   peso 0 a un componente y su ablación deja de medir nada (aquí
   vectores). Exigir declarar qué pasa si un peso elegido es cero y
   cómo se renormaliza la ablación cuando la pieza apagada tenía
   peso 1 (división por cero en la primera corrida).
2. Sanidad de probabilidad: un bug de índices dio p>1 y bpb
   negativos sin que ningún chequeo lo cazara antes de «medir».
   Exigir en el plan una comprobación declarada p en [0,1] /
   suma de distribución, o un control de cordura con umbral.
3. Ancla de protocolo: comparar contra una cifra citada (unigrama
   4,85) exige declarar que el protocolo de posiciones/suavizado es
   el mismo; aquí difería y la cláusula falló por protocolo, no por
   el artefacto.
