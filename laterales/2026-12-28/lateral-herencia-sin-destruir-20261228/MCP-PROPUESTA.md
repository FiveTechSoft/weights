# Propuesta MCP (uso real 2026-12-28, sin tocar el servidor)

`validate_plan kind='lateral'` marcó ausente `metrica_secundaria`
cuando el plan decía «metrica_secundaria dolores <= 10/100»; solo lo
reconoció como «metrica secundaria con umbral:». Propuesta: aceptar
también la forma con guion bajo seguida de umbral numérico, o que el
mensaje `needs` cite la frase exacta que busca. El plan se corrigió y
validó 17/17 antes de medir; propuesta sin encolar, se aplica al
cerrar la 187 con el parche MCP verificado si encaja.
