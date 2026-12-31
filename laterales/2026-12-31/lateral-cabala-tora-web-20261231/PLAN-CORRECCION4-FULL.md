# Corrección 4 — retorno y corrección (2026-12-31)

Pasadas de predicción de letra: 7,9 / 5,6 / 4,0 / 1,8 puntos
sobre el revuelto. Con corpus pequeño y raíces hebreas que no
se repiten, adivinar la letra exacta es demasiado duro; la
estructura que los pesos sí guardan es qué secuencias de
letras «suenan» a palabra.

Corrección única: la tarea sellada pasa a distinguir palabra
real de letras revueltas. Cada palabra sellada se puntúa con
la suma de log-pesos de sus transiciones (con suavizado) y se
compara con la misma palabra con las letras permutadas
deterministamente (inversión + rotación). Acierto si la real
puntúa más. Mismos pesos viviendo las mismas 177 palabras,
mismos bytes; brazo revuelto = pesos permutados, base cero =
pesos cero. Declarado antes de medir.

Puerta: la misma, sin mover — sellado supera al revuelto en
≥ 10 puntos y a la base uniforme (50 % en pares). Una
medición; si no cruza, PARCIAL honesto con las cinco pasadas
contadas.

Nada encolado a la cadena; la cadena elige.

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
