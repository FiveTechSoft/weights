# Propuesta MCP (desde el uso, 2026-12-31)

`validate_plan` valida el plan, pero nada comprueba que el
lienzo de una demo embebida tenga el mismo ratio que el
contenedor que la muestra: el Rubik se estiró x1,51 en el
carrusel sin que ninguna puerta lo viera. Propuesta: una
herramienta `check_embed_aspect` (o cláusula en
`validate_plan` para laterales web) que reciba ratio de
lienzo y ratio de contenedor y devuelva el factor de
estirado, con umbral 1,00 ± 0,01. Sin encolar: candidato
para cuando la cadena elija pieza de MCP.
