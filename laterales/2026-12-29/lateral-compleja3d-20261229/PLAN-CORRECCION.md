# Correccion compleja 3D (2026-12-29)

Retorno y correccion tras principal PARCIAL 4/5 honesto
(results-principal.json): receta 100,0% retenido_ood,
aprendiz juicio 99,56% pero generacion 73,97%, por debajo
del umbral_numerico de la puerta original. Causa medida,
dos defectos contra lo declarado en PLAN.md, no contra la
puerta: (1) el transporte radial de antipoda/espejo/giro72
desde la capa externa no conservaba la capa: componer
ida a capa 0 y vuelta admitia cualquier capa destino,
cuando las tres relaciones se declararon misma capa; el
aprendiz producia objetivos en capa equivocada. (2) el
recorrido musical partia del vertice-eje del giro72, que
es punto fijo de la rotacion: la orbita no se movia de
direccion, contra lo declarado (orbita giro72). Correccion
de una cosa por defecto, sin mover la puerta: transporte
restringido a ida y vuelta a la misma capa, y recorrido
desde una direccion fuera del eje. Misma puerta de
PLAN.md, mismos brazos, controles, control_revuelto,
constante, bytes, metrica_secundaria, checkpoint
results.json, presupuesto CPU segundos y parada: no se
ajustan semillas, geometria, palabras ni umbrales tras ver
resultados; veredicto honesto. Fuera de la cadena,
sin_tocar_cadena, ronda 187 intacta, sin_push, sin commit,
nada_encolado, data/nanowsp_key.npz intacto, sin tocar
roadmap, tests ni workflows. MCP real validate_plan
kind='lateral' antes de re-medir: mcp. Presupuesto de
bytes a igual coste: receta 20 bytes, revuelto 20 bytes.
Nada encolado a la cadena; la cadena elige. Umbral
numérico de la puerta: retenido_ood >= 90% y generación y
juicio >= 85% en receta y aprendiz, controles <= 65%.
Umbral de metrica secundaria declarado: rechazo fuera de
mundo >= 95%. Riesgos: los mismos
de PLAN.md (forma dada, mundo miniatura, gusto no medido).
