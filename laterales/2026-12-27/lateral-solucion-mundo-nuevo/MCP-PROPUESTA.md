# Propuesta MCP desde lateral solución mundo nuevo (2026-12-27)

Uso real: `validate_plan kind='lateral'` por stdio con el venv del repo
validó el plan 17/17 antes de medir. Incidente menor: con el python del
sistema el servidor no arrancó (stdout vacío, JSONDecodeError en el
cliente); con `venv/bin/python` funcionó. Propuesta: que el cliente de
validación declare/documente el intérprete esperado o que el servidor
emita un error legible por stderr al fallar el arranque.

Lo que el uso reveló que validate_plan no exige y esta lateral necesitó
declarar por su cuenta:

1. Mundo diagnóstico sin estructura: cuando la pregunta es «¿el cuello
   es el mundo o la pieza?», exigir un brazo/mundo donde la información
   no exista (W2 aleatorio) para separar crear información de inventarla.
2. Supervivencia derivada: si una métrica de vida se deriva de accuracy
   (energía comida/dolor), exigir declarar energía inicial, coste por
   dolor y orden de la corriente, para que no se ajuste a posteriori.
3. Origen de la información: declarar qué estructura del mundo hace
   elaborable la información (alias observables, contexto que habla) y
   qué pasa si se quita (ablación sin contexto), no solo la ablación de
   la pieza.

Sin tocar el servidor; recoger con el parche MCP pendiente al cerrar la
187 si encaja.
