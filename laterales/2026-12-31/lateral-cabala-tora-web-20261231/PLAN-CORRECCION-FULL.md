# Corrección — retorno y corrección (2026-12-31)

Primera pasada: aprendiz 11,2 % (10/89) frente a revuelto
3,4 % (3/89): diferencia 7,9 puntos, bajo la puerta de 10.
Veredicto de esa pasada: no cruza.

Diagnóstico: la matriz de transición es dispersa (74 palabras);
cuando la letra actual nunca se vivió con continuación, el
argmax cae en la primera letra. Corrección única, principista:
respaldo (backoff) a la frecuencia general de cada letra como
siguiente — puntuación = conteo de transición + 0,5 ×
frecuencia unigrama normalizada de la letra candidata, todo
contado viviendo las mismas palabras de entrenamiento. Mismos
bytes de pesos declarados (la frecuencia es la suma por
columnas de la propia matriz más conteo de inicios, derivada,
sin pesos extra).

Puerta: la misma, sin mover — sellado supera al revuelto en
≥ 10 puntos y a la base uniforme. Una sola medición tras la
corrección; si no cruza, PARCIAL honesto.

## Declaraciones MCP

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json, reanudacion desde results.json y la pagina
generada. Presupuesto CPU segundos: 600 maximo.
Parada declarada: no se ajustan semillas ni umbrales tras
ver resultados; si no cruza, parada y veredicto honesto.
Riesgos declarados antes de medir: la vista previa puede
cambiar por laterales en paralelo; la subida del enlace
puede devolver 429.
Metrica secundaria: guematria exacta de la palabra por
defecto, umbral declarado = 53.
Brazos de comparacion declarados a igual coste: aprendiz,
control_revuelto (pesos permutados), constante (paso cero)
y base (pesos cero) para el nucleo de prediccion.
Presupuesto de bytes a igual coste: pesos contados en
float32, mismos bytes en todos los brazos.
Controles declarados: revuelta, apagada (constante cero) y
sin memoria (base estatica). Medida en retenido_ood sellado:
palabras nunca vividas, fuera de distribucion de la vida del
aprendiz. Veredicto POSITIVO solo si cruza toda la puerta;
si no, PARCIAL o NEGATIVO honesto.

Nada encolado a la cadena; la cadena elige.
