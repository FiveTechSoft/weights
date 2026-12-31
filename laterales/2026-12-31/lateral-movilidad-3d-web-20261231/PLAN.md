# Lateral movilidad 3D llamativo web (2026-12-31)

Antonio el 2026-12-31: «el ejemplo de movilidad es 2D, lo
queremos 3D y muy llamativo». Pregunta: puede la pagina del
piloto de movilidad pasar a una escena 3D muy llamativa
(corredor urbano con edificios, coches y bus en perspectiva,
camara arrastrable) conservando exactamente el mismo nucleo
de aprendizaje ya medido (7 pesos, 14 bytes, ridge cerrado,
datos simulados declarados) y las mismas cifras selladas,
verificado en node con el nucleo identico al de la pagina.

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

Pagina autocontenida sin red en
parche/docs/libro/piloto-movilidad-3d.html. Canvas 2D con
proyeccion 3D propia (yaw/pitch arrastrables, perspectiva,
edificios con ventanas encendidas a ambos lados, carretera
con carriles, coches y bus con volumen y sombra, semaforos,
lluvia si el rasgo lluvia es alto, conos de obras, color y
densidad del trafico segun la congestion predicha); sin
librerias ni CDN. Nucleo puro JS entre marcadores
CORE-BEGIN/CORE-END: el mismo de pilotos_categorias
(movilidad: 6 rasgos, ley oculta declarada, mulberry32,
ridge cerrado, 240 episodios de vida en lotes de 20,
retenido_ood sellado 120 episodios nunca vividos).
Presupuesto de bytes a igual coste: 14 B en todos los brazos.
Controles a igual coste de bytes (14 B): constante = pesos
cero, control_revuelto = pesos permutados mismos bytes,
base = predecir la media. metrica_secundaria: tamano de
pagina; umbral de metrica secundaria declarado: < 60 KB.
Vista previa privada actualizada: la tarjeta de movilidad
de web-nueva-wsplang-preview.html pasa a la pagina 3D nueva
embebida; sin aplicar al repo (web publica sigue antigua
hasta cierre 187). Frase de Antonio en pagina: «Un modelo
estatico de IA esta muerto. Los modelos de IA nuestros
estan vivos.» Slogan: «Tecnologia para mejorar la vida de
todos».

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, con umbral_numerico en cada clausula:
1. Pagina existe, sin red (0 http/https/src= salvo enlace
   GitHub declarado), canvas, proyeccion 3D yaw/pitch
   arrastrable, deslizadores de 6 rasgos, boton vivir 20
   episodios, pesos visibles que se mueven.
2. Nucleo identico pagina==node (extraccion por marcadores,
   hash igual) y en node: R2 sellado aprendiz >= 0,80,
   MAE <= 0,08, revuelto R2 <= aprendiz - 0,30, constante
   R2 <= 0,10 (mismas cifras que el piloto 2D: no se
   maquilla nada al pasar a 3D).
3. Pesos cambian entre lotes: distancia > 0,01.
4. Determinismo 2/2 en node (mismas cifras exactas).
5. Pagina < 60 KB; regeneracion byte-identica; bytes=14 e
   I declarados en results.json.
6. Vista previa actualizada: tarjeta movilidad 3D y pagina
   embebida identica a la del parche (relectura).
PARCIAL si cruzan 1 y 2 pero no todo. NEGATIVO en otro
caso. Veredicto honesto (veredicto). Riesgos: datos
simulados declarados, ley lineal construida, rasgos dados,
render 3D propio sin WebGL, parche no aplicado hasta
cierre 187 (web publica sigue antigua). Siguiente pieza
sin encolar: aplicar al cierre 187 y avisar a Antonio.
