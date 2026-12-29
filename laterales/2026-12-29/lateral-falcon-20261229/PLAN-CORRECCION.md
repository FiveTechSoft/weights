# Correccion lateral Falcon (2026-12-29)

Retorno y correccion tras principal PARCIAL honesto:
falcon retenido_ood 100%, retencion y adaptacion 100%,
dolores 2,077 por 100, supervivencia 100%, mismo_paso 0%,
constante 0%, rechazo 100%, pero control_revuelto 100%
y la clausula 4 no cruzo. Causa medida: permutar las
coordenadas de phi de forma consistente al escribir y al
leer es solo renombrar dimensiones; la matriz aprende el
operador permutado y deduce igual. El control no destruia
la asociacion, solo la reetiquetaba.

Una sola cosa cambia, misma puerta sin mover: el
control_revuelto escribe como falcon y lee con las
coordenadas de phi permutadas (equivalente a permutar las
columnas de W tras la vida, mismos bytes que viajan).
Todo lo demas identico: brazos, semilla, bytes, mundo,
fases, umbral_numerico de cada clausula, metrica_secundaria
de rechazo, checkpoint results.json, presupuesto CPU
segundos 10 semillas, parada sin ajustar tras ver
resultados, veredicto honesto, riesgos de PLAN.md.
Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, nada_encolado. MCP validate_plan kind='lateral'
antes de remediar, mas server_info y round_status: mcp.
controles: control_revuelto corregido y constante.
retenido_ood e I como en PLAN.md.
576 bytes que viajan, identicos en todos los brazos.
sin_push, sin commit por el agente lateral.
nada_encolado: nada encolado a la cadena; la cadena elige.
metrica_secundaria: rechazo fuera de mundo; umbral de
metrica secundaria >= 95% en la clausula 5.
Presupuesto de bytes a igual coste: igual bytes en todos.
