# Lateral movilidad mucho mas realismo web (2026-12-31)

Antonio el 2026-12-31: «dale mucho mas realismo al ejemplo vivo
de movilidad». Pregunta: puede la pagina 3D del piloto de
movilidad ganar mucho realismo visual (cielo al atardecer con
nubes, edificios con fachadas variadas balcones y ventanas,
arboles, aceras, pasos de cebra, semaforos que ciclan, coches
con ruedas que giran cristales faros con cono de luz pilotos de
freno e intermitentes, bus detallado, peatones, ciclista,
sombras suaves, reflejos y charcos con lluvia, niebla de
profundidad, senales y parada de bus) conservando exactamente
el mismo nucleo de aprendizaje ya medido (7 pesos, 14 bytes,
ridge cerrado, datos simulados declarados) y las mismas cifras
selladas, verificado en node con el nucleo identico al de la
pagina.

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
ordenacion por profundidad) y render realista por capas:
cielo degradado atardecer, sol bajo, nubes en deriva, skyline
lejano con niebla, edificios cercanos con fachada techo
balcones toldos y ventanas encendidas segun evento, arboles
con copa y tronco, aceras con bordillo, calzada con asfalto
texturizado carriles flechas y pasos de cebra, semaforos con
ciclo real que detienen el trafico, farolas con halo, coches
con carroceria cabina cristales ruedas giratorias faros con
cono pilotos e intermitentes, bus con ventanillas y parada,
peatones caminando por la acera, ciclista, lluvia con
salpicaduras charcos y reflejos en asfalto mojado segun el
rasgo lluvia, conos de obras segun obras, densidad velocidad
y frenadas segun la congestion predicha por el modelo vivo;
sin librerias ni CDN. Nucleo puro JS entre marcadores
CORE-BEGIN/CORE-END: identico byte a byte al del piloto 3D ya
positivo (movilidad: 6 rasgos, ley oculta declarada,
mulberry32, ridge cerrado, 240 episodios de vida en lotes de
20, retenido_ood sellado 120 episodios nunca vividos).
Presupuesto de bytes a igual coste: 14 B en todos los brazos.
Controles a igual coste de bytes (14 B): constante = pesos
cero, control_revuelto = pesos permutados mismos bytes,
base = predecir la media. metrica_secundaria: tamano de
pagina y rasgos de realismo presentes; umbral de metrica
secundaria declarado: pagina < 90 KB y >= 18 rasgos de
realismo verificables por marcador en el codigo.
Vista previa privada actualizada: la tarjeta de movilidad de
web-nueva-wsplang-preview.html pasa a la pagina realista nueva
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
2. Realismo: >= 18 rasgos de realismo presentes por marcador
   (cielo, nubes, skyline, fachadas, balcones, arboles,
   aceras, cebra, semaforos, farolas, ruedas, faros cono,
   pilotos freno, intermitentes, bus, peatones, ciclista,
   sombras, lluvia salpicaduras, charcos reflejos, niebla,
   senales, parada bus).
3. Nucleo identico pagina==node (extraccion por marcadores,
   hash igual al piloto anterior) y en node: R2 sellado
   aprendiz >= 0,80, MAE <= 0,08, revuelto R2 <= aprendiz
   - 0,30, constante R2 <= 0,10 (mismas cifras que antes:
   el realismo no maquilla nada).
4. Pesos cambian entre lotes: distancia > 0,01.
5. Determinismo 2/2 en node (mismas cifras exactas).
6. Pagina < 90 KB; regeneracion byte-identica; bytes=14 e
   I declarados en results.json.
7. Vista previa actualizada: tarjeta movilidad realista y
   pagina embebida identica a la del parche (relectura).
PARCIAL si cruzan 1, 2 y 3 pero no todo. NEGATIVO en otro
caso. Veredicto honesto (veredicto). Riesgos: datos
simulados declarados, ley lineal construida, rasgos dados,
render 3D propio sin WebGL ni texturas fotograficas, parche
no aplicado hasta cierre 187 (web publica sigue antigua).
Siguiente pieza sin encolar: aplicar al cierre 187 y avisar
a Antonio.
