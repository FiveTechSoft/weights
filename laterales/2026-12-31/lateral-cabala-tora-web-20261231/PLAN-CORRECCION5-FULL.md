# Corrección 5 — retorno y corrección (2026-12-31)

Corrección 4 (palabra real frente a revuelta): aprendiz
45,6 % frente a revuelto 43,0 % — ni siquiera supera el 50 %.
Diagnóstico: con transiciones selladas casi todas no vistas,
el denominador por fila penaliza salir de letras frecuentes
y premia salir de letras raras: artefacto de suavizado, no
aprendizaje.

Corrección única, forma estándar de modelo de lenguaje:
puntuación interpolada con respaldo unigrama,
P(siguiente|actual) = (conteo + 2·frecuencia_unigrama) /
(total_fila + 2), frecuencia derivada de la propia matriz.
Misma tarea, mismos pesos, bytes y brazos. Declarado antes
de medir.

Puerta: la misma, sin mover — ≥ 10 puntos sobre el revuelto
y sobre el 50 %. Una medición; si no cruza, PARCIAL honesto
con todas las pasadas contadas y la reproducción visual como
entrega principal.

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
