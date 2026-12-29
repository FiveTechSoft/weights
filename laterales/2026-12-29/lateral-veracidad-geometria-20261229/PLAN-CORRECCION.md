# Corrección veracidad y geometría (2026-12-29)

Retorno al último positivo: cláusulas 1-6 de PLAN.md cumplieron
(ley simple/compleja sellado 100%, sin ley sellado ~8,5% pese a
tabla en vida 99,5%, marca espuria vida 80,0% sellado 8,5%,
mejor de 500 aleatorias sellado 8,1%, dibujo con ley 0,0 mm sin
ley 15,9 mm). Principal NEGATIVO 6/8 honesto, sin mover su
puerta: falló la 7 porque el ajuste Fourier con 40 puntos
aleatorios y 31 parámetros está mal condicionado (R² sellado
catastrófico incluso sobre seno con ley: defecto de diseño de
medida, no de la hipótesis) y la 8 porque la falsa veracidad
del criterio A fue 38,4% y no ≥ 50%: A también declara los
verdaderos, así que el porcentaje depende de la mezcla de
pretendientes; la medida honesta es falsos declarados por
semilla.

Una sola cosa cambia (diseño de medida numérico y su criterio):
puntos de vida uniformes en rejilla (40 puntos equiespaciados,
diseño ortogonal para Fourier) en vez de aleatorios, y criterio
A numérico correlación en vida ≥ 0,80 (el umbral ya declarado
en la cláusula 7 principal) con falsa veracidad contada en
falsos por semilla. Todo lo demás idéntico: 20 semillas, mundos,
brazos, controles control_revuelto y constante, retenido_ood,
bytes que viajan, presupuesto de bytes a igual coste,
metrica_secundaria reportada. Fuera de la cadena,
sin_tocar_cadena, ronda 187 intacta, sin_push, sin commit ni push por el agente lateral, nada_encolado, nada encolado a la cadena; la cadena elige,
checkpoint results.json (principal conservado en
results-principal.json). MCP validate_plan kind='lateral' antes
de remediar. Parada: sin ajustar semillas ni umbrales tras ver
la corrección. Veredicto honesto, riesgos los de PLAN.md.

## Puerta de corrección (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula, medias de
20 semillas:
1-6. Idénticas a PLAN.md y cumplen.
7. Ruido numérico con rejilla uniforme: correlación en vida
   Fourier sobre ruido ≥ 0,80 y R² sellado ≤ 0,10; sobre
   sin(2πx) R² sellado ≥ 0,90.
8. Falsa veracidad: criterio A declara ≥ 2 falsos por semilla
   en media (tabla sin ley y Fourier ruido) y su falsa
   veracidad > 0%; criterio B 0 falsos y declara el símbolo de
   ley simple en ≥ 18/20 semillas.
PARCIAL si 1, 3, 6 y 8 cumplen. NEGATIVO en otro caso.
