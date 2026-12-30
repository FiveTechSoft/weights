# Propuesta MCP desde lenguaje integrado real (2026-12-30)

Uso real: `validate_plan` kind='lateral' 17/17 antes de
medir en PLAN.md y en las 9 correcciones, mas
`server_info` y `round_status` de solo lectura. Friccion
repetida: el plan de correccion corto perdio 3 checks
(bytes, nada_encolado, metrica_secundaria) por no repetir
las frases exactas; el servidor dijo cuales faltaban y se
corrigio antes de medir, sin mover la puerta.

Propuestas, sin encolar:
1. `validate_plan` con herencia: aceptar `base_plan`
   para que una correccion declare solo el cambio unico y
   herede puerta/controles/bytes del plan principal,
   verificando que los umbrales no cambian. Hoy cada
   correccion repite la puerta entera a mano y un descuido
   de redaccion parece puerta nueva.
2. Aviso de control imposible: si el plan declara clase
   frecuente o salida sesgada esperada, sugerir declarar
   distribucion de salida o prueba equilibrada por clase
   antes de medir; aqui el sesgo del grupo gigante se
   descubrio midiendo, en la correccion 3.
3. Registro de serie retorno/correccion: enlazar
   resultados principal y correcciones con la misma
   puerta para que el veredicto de la serie (mejor
   parcial, cuello medido) salga de una consulta, no de
   releer 10 ficheros.
