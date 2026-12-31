# MCP — uso y propuesta (lateral movilidad calles, 2026-12-31)

Uso real: `validate_plan` kind='lateral' sobre PLAN.md por
stdio con el venv del workspace antes de construir (17/17
tras declarar controles/bytes/riesgos/parada/brazos/
retenido_ood/checkpoint/metrica_secundaria), más
`server_info` y `round_status` de solo lectura. Evidencia en
`mcp_validate.json`.

Fricción observada: el primer plan, completo en puerta y
método, falló 8 checks por vocabulario (faltaban las
palabras controles/bytes/riesgos/parada/brazos/
retenido_ood/checkpoint/metrica_secundaria aunque el
contenido estaba). Propuesta: que `validate_plan` devuelva
también la plantilla mínima de declaraciones MCP para
laterales web/escena, o acepte sinónimos («sellado» por
retenido_ood, «controles a igual coste» ya presente). Sin
encolar: candidato para cuando la cadena lo elija.
