# Corrección 11 — retorno y corrección (2026-12-31)

Corrección 10: aprendiz 53,8 % frente a revuelto 52,3 %
(1,5 puntos). Diagnóstico: los bigramas de letras en hebreo
apenas separan, porque las letras frecuentes (י ה ו מ ת)
forman bigramas comunes también al permutar. La estructura
hebrea vive en trigramas: prefijos y sufijos de tres letras.

Corrección única: pesos de trigramas de letras (22³ =
10.648 pesos, 42.592 bytes en float32, mismos bytes en
todos los brazos), vividos en la primera mitad de Génesis 1
con marcas de inicio/fin de palabra; puntuación suma de
log(1+conteo) de trigramas. Sellado: palabras únicas de la
segunda mitad no vistas en la primera, real frente a
permutada con semilla, empate medio. Declarado antes de
medir.

Puerta: la misma, sin mover — ≥ 10 puntos sobre el revuelto
y sobre el 50 %. Una medición; si no cruza, PARCIAL honesto
con todas las pasadas contadas y la reproducción como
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
