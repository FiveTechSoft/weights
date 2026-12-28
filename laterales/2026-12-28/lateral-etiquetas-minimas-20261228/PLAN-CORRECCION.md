# Corrección etiquetas mínimas (retorno y corrección)

El intento principal salió PARCIAL: curva mínimo 6 etiquetas
y biblioteca dentro 99,9-100% y fuera tabla600 97,6%, pero
la cláusula 4 falló: barajado control_revuelto en producto
54,3% > 25%. Causa medida: aceptar si validación mejora a lo
heredado (27,8% en producto) deja pasar formas a medias que
el barajado elige al azar y la validación real selecciona;
además lo heredado ya vale 27,8%, así que <=25% era
inalcanzable con rollback a lo heredado. No se mueve la
puerta original: queda PARCIAL en results.json.

Corrección desde el positivo, declarada antes de medirla:
aceptación absoluta —solo se acepta la forma elegida si su
validación >= 85%, si no rollback a lo heredado— en vieja,
biblioteca y barajado; fuera de biblioteca, si biblioteca
no valida >=85%, tabla <=600 como antes. Mismas formas,
96 etiquetas 48+48, 1000 ensayos, ruido 5%, retenido_ood
144 celdas, presupuesto de bytes 544 B que viajan, constante
y rechazo fuera de mundo 100%. Fuera de la cadena,
sin_tocar_cadena, ronda 187 intacta, sin_push, sin commit
ni push, nada_encolado. MCP validate_plan kind='lateral'
antes de medir. Checkpoint results-correccion.json.
Presupuesto CPU segundos: una pasada de formas.

Puerta de corrección, POSITIVO si todo, umbral_numerico:
1. Biblioteca dentro >= 85% en las tres formas.
2. Fuera: vieja y biblioteca < 85%, final con tabla <=600
   etiquetas >= 85%.
3. Barajado producto <= nada + 5 puntos (el control no
   compra nada sobre lo heredado) y constante <= 25%.
4. Bytes <= 1536, rechazo 100%, dolores metrica_secundaria
   <= 15/100 y supervivencia >= 90% en biblioteca dentro.
PARCIAL si biblioteca dentro >=85% en dos formas y rechazo
100%. NEGATIVO en otro caso. Veredicto honesto (veredicto).
Parada declarada (parada): no se ajustan umbral 85%, formas
ni ensayos tras ver resultados. Riesgos: los del PLAN.md;
biblioteca contiene las formas dentro por construcción.

Nada encolado a la cadena; la cadena elige. Umbral
metrica_secundaria: dolores <= 15/100, supervivencia >= 90%.
