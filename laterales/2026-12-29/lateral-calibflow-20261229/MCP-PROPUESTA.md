# Propuesta MCP desde el uso (lateral CalibFlow)

Uso real: validate_plan 17/17 antes de medir, server_info y
round_status de solo lectura. Friccion: dos checks
(nada_encolado, metrica_secundaria) exigen frases exactas
que el primer borrador no traia; el mensaje de missing lo
resolvio en un intento.

Mejora propuesta sin aplicar (repo intacto, ronda 187 en
curso): que validate_plan reconozca en laterales de fusion
tres clausulas propias: igual bytes entre brazos, coste de
mirar contado en la misma moneda que las etiquetas, y
retencion y absorcion como metricas separadas (no un unico
retenido_ood). Aplicar al cerrar la 187 con el resto de
propuestas MCP acumuladas.
