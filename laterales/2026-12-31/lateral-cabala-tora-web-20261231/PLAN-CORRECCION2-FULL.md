# Corrección 2 — retorno y corrección (2026-12-31)

Pasada 1: 11,2 % frente a 3,4 % revuelto (7,9 puntos).
Corrección 1 (respaldo unigrama): 12,4 % frente a 6,7 %
(5,6 puntos). Ninguna cruza la puerta de 10 puntos; el
respaldo se queda porque es principista, pero el cuello es
el tamaño del corpus: 74 palabras de entrenamiento dan una
matriz demasiado dispersa y una medida sellada de solo 89
pasos.

Corrección única: ampliar el corpus escrito a mano de 111 a
unas 240 palabras hebreas comunes (familia, cuerpo, casa,
comida, tiempo, naturaleza, verbos), mismo reparto
determinista entrenamiento/sellado 2/3-1/3, mismo modelo,
mismos brazos y bytes.

Puerta: la misma, sin mover — sellado supera al revuelto en
≥ 10 puntos y a la base uniforme. Una medición tras la
corrección; si no cruza, siguiente corrección declarada o
PARCIAL honesto con todas las pasadas contadas.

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
