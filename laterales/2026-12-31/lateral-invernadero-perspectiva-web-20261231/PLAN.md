# Lateral invernadero ligeramente desde arriba en perspectiva (2026-12-31)

Antonio el 2026-12-31: «el invernadero ha de verse
ligeramente desde arriba en perspectiva». Pregunta: abre la
demo del invernadero por defecto —y vuelve la vista normal
del boton cenital— en perspectiva oblicua ligeramente alta,
sin llegar a cenital y sin romper el nucleo medido ni la
demo en marcha.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 600 maximo.
Parada declarada: no se ajustan semillas ni umbrales tras
ver resultados; veredicto honesto.
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Diseno declarado

Base: la pagina embebida actual de la vista previa
(piloto-agro, ya solo titulo y con boton cenital), no una
version vieja. Cambio solo de camara por defecto:
1. Pitch inicial, de deriva automatica y de vuelta de la
   vista normal: de 0.34 rad (19,5 grados) a 0.62 rad
   (35,5 grados), ligeramente desde arriba. Deriva suave
   +-0.03 rad igual, luego rango 0.59-0.65 rad.
2. Perspectiva oblicua conservada: yaw -0.42 +-0.09 igual,
   zoom 1 igual; no es cenital (umbral fondo cenital
   pitch > 1.15 intacto) y el boton «Vista desde arriba»
   sigue llevando a pitch 1.52 y volviendo a la nueva
   vista normal 0.62.
3. Nucleo intacto: mismos 7 pesos, 14 bytes, ridge cerrado,
   datos simulados declarados; el aprendizaje no cambia.
   Medida en retenido_ood: 120 episodios sellados nunca
   vividos, igual que en el piloto ya positivo.
Presupuesto de bytes a igual coste: 14 B en todos los
brazos. Controles a igual coste de bytes (14 B):
constante = pesos cero, control_revuelto = pesos permutados
mismos bytes, base = predecir la media. metrica_secundaria:
pitch por defecto y operaciones de dibujo por frame;
umbral de metrica secundaria declarado: pitch por defecto
entre 0.55 y 0.70 rad y >= 2000 operaciones/frame en node
con stub (150 frames sin errores entre vista por defecto y
cenital).
Vista previa privada actualizada: la tarjeta de agro de
web-nueva-wsplang-preview.html pasa a la pagina nueva
embebida y anuncia la perspectiva ligeramente desde arriba;
sin aplicar al repo.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, con umbral_numerico en cada clausula:
1. Pitch por defecto 0.62 rad en los 3 sitios (inicial,
   deriva, vuelta de vista normal), 0 sitios con el viejo
   0.34 de camara, y rango de deriva 0.59-0.65 rad dentro
   de 0.55-0.70 y por debajo del umbral cenital 1.15.
2. Perspectiva conservada: yaw -0.42 en inicial/deriva/
   vuelta y boton cenital pitch 1.52 intacto; geometria
   del suelo a pitch 0.62: esquinas del suelo dentro del
   lienzo 1120x560 (margen >= 0 px) y alto en pantalla
   del suelo >= 1.15 veces el alto a pitch 0.34 (se ve
   mas el plano/hileras desde arriba).
3. 150 frames sin errores en node (75 por defecto + 75
   cenitales con el boton real) y vuelta del boton a la
   vista normal sin errores (10 frames mas).
4. Nucleo identico al del piloto salvo el nombre WSPLang
   en un comentario (hash normalizado igual al core.js del
   piloto) y en node: R2 sellado aprendiz >= 0,80,
   MAE <= 0,08, revuelto R2 <= aprendiz - 0,30,
   constante R2 <= 0,10.
5. Determinismo 2/2; pagina < 110 KB; bytes=14 e I en
   results.json.
6. Vista previa actualizada: pagina embebida identica a la
   del parche (relectura) y tarjeta que anuncia la
   perspectiva ligeramente desde arriba.
PARCIAL si cruzan 1, 2 y 4 pero no todo. NEGATIVO en otro
caso. Veredicto honesto (veredicto). Riesgos: datos
simulados declarados, render propio sin WebGL ni texturas
fotograficas, sin captura en navegador real, parche no
aplicado a la web publica. Siguiente pieza sin encolar:
aplicar a la web publica y avisar a Antonio.
