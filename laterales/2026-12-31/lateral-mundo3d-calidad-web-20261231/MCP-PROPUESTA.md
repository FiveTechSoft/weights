# Propuesta MCP (uso real en este lateral)

Usado: validate_plan 17/17 antes de construir, server_info,
round_status. Friccion: validate_plan exige vocabulario
exacto (controles/bytes/brazos/retenido_ood/constante/
checkpoint/metrica_secundaria) sin decir que palabras busca;
la primera version del plan fallo 8/17 y hubo que copiar la
estructura de un plan anterior. Propuesta: que el error
incluya un ejemplo minimo de frase por chequeo, o que
acepte sinonimos obvios («sellado nunca vivido» =
retenido_ood, «20 bytes» = bytes). Tambien: herramienta
verify_page que extraiga el nucleo entre marcadores, lo
ejecute en node y devuelva hash + sellado, para no repetir
verify.js en cada lateral web.
