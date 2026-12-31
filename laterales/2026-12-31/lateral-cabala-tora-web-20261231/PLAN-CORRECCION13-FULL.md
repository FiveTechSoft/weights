# Corrección 13 — retorno y corrección (2026-12-31)

Corrección 12: aprendiz 53,1 % frente a revuelto 49,5 %
(3,6 puntos). Antonio añade el marco del Séfer Yetzirá:
22 letras en 3 madres (א מ ש), 7 dobles (ב ג ד כ פ ר ת) y
12 simples, 231 puertas (pares de letras), raíces y
guematría. La demo lo incorpora como clasificación y
conexiones verificables.

Corrección única de aprendizaje: trigramas con marcas de
inicio y fin de palabra (24 símbolos, 24³ = 13.824 pesos,
55.296 bytes en float32, mismos en todos los brazos),
porque prefijos y sufijos hebreos viven en los bordes.
Entrena viviendo Génesis 1 completo; sellado amplio sin
solape; misma tarea y empate medio. Declarado antes de
medir.

Puerta: la misma, sin mover — ≥ 10 puntos sobre el revuelto
y sobre el 50 %. Si no cruza, veredicto PARCIAL honesto:
reproducción y Séfer Yetzirá verificados, aprendizaje
sellado bajo la puerta, con las trece pasadas contadas.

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
