# Correccion geometria viva (2026-12-31)

Principal NEGATIVO en clausula 2: el indice O final fue
0,165 porque la medida de relaciones declarada era falsa:
las cuerdas estrella paso 5 entre 24 nodos NO miden todas
igual ni en la figura verdadera (base dada rel=0,167);
la simetria de orden 4 hace que las longitudes se repitan
con periodo 6 nodos, con 4 valores distintos. El resto
cruzo: acierto sellado final 100%, revuelto 0%, constante
0%, simetria 0,993, 3 armonicos, pesos cambian siempre.

Retorno y correccion: volver al ultimo positivo (todo lo
demas), cambiar UNA cosa: la medida de relaciones pasa a
la relacion que la simetria si implica: fraccion de k en
0..23 con |len_k - len_{k+6}| <= 2% de la mediana, donde
len_k es la cuerda paso 5 desde el nodo k. En la figura
verdadera vale 1 exacto. Misma puerta, mismos umbrales,
mismas semillas: O final >= 0.8 y O crece de generacion 5
a final. Fuera de la cadena, sin_tocar_cadena, ronda 187
intacta, sin_push, nada_encolado, mcp validate_plan
kind='lateral' antes de remediar, controles
control_revuelto y constante, retenido_ood sellado,
bytes 96, riesgos y parada declarados, veredicto honesto,
umbral_numerico intacto, checkpoint results.json,
metrica_secundaria RMSE <= 0.05.
Presupuesto de bytes a igual coste: 96 B contados.
Sin commit ni push por el agente lateral. Nada encolado
a la cadena; la cadena elige. Umbral de metrica
secundaria declarado: RMSE sellado <= 0.05.
