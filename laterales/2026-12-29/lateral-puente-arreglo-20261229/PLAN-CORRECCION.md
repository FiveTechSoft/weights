# Corrección puente arreglo: herencia iterada (2026-12-29)

Retorno y corrección tras principal NEGATIVO honesto
(results-principal.json): arreglo_activo OOD 63,39% a 800
y 64,25% a 200, acierto de categoría 44-46% —el verbo
respuesta del muestreo activo depende de las raíces
acompañantes y confunde la firma—; herencia pasiva
OOD 89,77% a 800 y 90,60% a 200, generación 96,7/98,3%
pero juicio 82,8% en ambas, acierto de categoría ~74% y
unas 9 parejas verbo-categoría falsas en la
compatibilidad completada. Base fija 25,0/25,45%, como
publicado. La puerta principal no se mueve; este plan
declara una puerta nueva antes de medir la corrección.
Definición operativa: **I = (retenido_ood% −
control_revuelto%) / bytes que viajan × 1000**.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, más server_info
y round_status de solo lectura: mcp. Checkpoint:
results-correccion.json. Presupuesto CPU segundos: 10
semillas por escala y brazo, determinismo repetido. Parada
declarada: no se ajustan semillas, vocabulario, ley, tareas
ni umbrales tras ver resultados; veredicto honesto. Riesgos
declarados abajo.

## Retorno y un solo cambio

Retorno al último paso casi positivo: herencia pasiva con
compartir símbolo raíz/calificativo, mismas 600 acciones
pasivas y 39 frases de categoría, 639 frases en total, ni
una más. El muestreo activo se retira como brazo primario
porque midió peor y su causa está identificada: confunde
la firma. Un solo cambio: la clasificación de raíces pasa
de prototipo estimado solo con las ~3 raíces ancladas por
categoría a herencia iterada EM anclada: inicialización
con esos prototipos, asignación blanda de cada raíz no
anclada a las categorías de su hueco según su firma de
verbos, reestimación de la firma de cada categoría con
todas las raíces ponderadas por su asignación (anclas
fijas con peso 1, suavizado 0,5), iteración hasta que la
asignación dura no cambie o 50 iteraciones. Todo lo demás
idéntico: vida, tareas selladas idénticas por semilla,
compatibilidad completada con las raíces clasificadas,
bytes por raíz, controles.

brazos de la corrección: herencia_iterada (primario);
herencia y base_fija como referencia ya medida en las
mismas semillas; controles control_revuelto con las
categorías iteradas permutadas dentro de cada hueco y la
misma compatibilidad, tabla memorizada y constante.
Tareas: generación 300 con retenidos, juicio 300+300,
retenido_ood media. metrica_secundaria: rechazo fuera de
mundo 100 y comprensión 200; umbral de metrica secundaria
declarado en la cláusula 3 de la puerta. Presupuesto de
bytes a igual coste como en el plan principal.

## Puerta de la corrección (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula, medias
de 10 semillas:
1. herencia_iterada con vida fija: retenido_ood >= 90% en
   800 y en 200 (generación y juicio por separado >= 85%
   en ambas escalas).
2. control_revuelto y tabla <= 65% en 200 y 800; I > 0
   en ambas escalas.
3. rechazo fuera de mundo >= 95% en 200 y 800.
4. misma vida verificada: 600 acciones y 39 frases de
   categoría en todos los brazos, y herencia_iterada
   supera a base_fija en 800 por >= 50 puntos.
PARCIAL si herencia_iterada llega a >= 85% en 800 sin
cruzar la cláusula 1. NEGATIVO en otro caso.
Determinismo repetido cifras idénticas salvo cpu_seconds.
Veredicto honesto (veredicto). Riesgos: EM puede colapsar
o intercambiar etiquetas dentro de un hueco pese a las
anclas fijas; plantillas, categorías con nombre,
calificativos y morfología dados (forma dada); las 800 son
expresiones de 192 raíces, no 800 raíces independientes;
mundo cerrado, no español abierto ni LLM real; sin
gradiente, sí experiencia contada. Siguiente pieza sin
encolar: raíces independientes y categorías sin nombre, si
la cadena elige.
