# Lateral invernadero realista web (2026-12-31)

Antonio el 2026-12-31: «mejora el grafico de El invernadero
que aprende su clima, hazlo mas realista». Pregunta: puede la
pagina del piloto agro pasar a un invernadero mucho mas
realista, demo en marcha nada mas abrir, conservando
exactamente el mismo nucleo de aprendizaje ya medido (7 pesos,
14 bytes, ridge cerrado, datos simulados declarados) y las
mismas cifras selladas, verificado en node con el nucleo
identico al de la pagina y frames dibujados sin errores.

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
parche/docs/libro/piloto-agrotech-3d.html. Canvas 2D alta
resolucion (DPR) con proyeccion 3D propia (yaw/pitch
arrastrables, perspectiva, ordenacion por profundidad) y
render realista por capas: cielo fisico con sol y rayos
volumetricos, nubes multicapa sombreadas, montanas con
atmosfera, invernadero de cristal con paneles y marco de
aluminio, juntas, reflejo especular movil, condensacion con
gotitas que escurren, ventilacion cenital que abre segun
temperatura, pantalla termica enrollable, arcos, correas,
canalon, pilares y tirantes, ventiladores con rejilla y
aspas con desenfoque de movimiento y cono de aire, cultivo
de tomate con hilos tutores, tallos, hojas compuestas
dentadas con foliolos sombreados, flores amarillas y racimos
de tomates con brillo especular que se mecen con el viento,
sacos de sustrato con perlita y canaleta, pasillo de
hormigon con textura y charcos con reflejo, suelo con surcos
y grietas segun sequedad, riego por goteo con goteros y
suelo humedo, nebulizacion cenital con particulas y
arcoiris tenue, niebla de humedad, tanque con bomba, filtros,
tuberias y manometro, estacion de sensores con LED, abejas
polinizadoras, sombras proyectadas segun sol y sombra de
contacto, primer plano desenfocado, vineta y grano sutil;
sin librerias ni CDN. Demo en marcha al abrir: el modelo
vive episodios solo y reescribe sus pesos delante del
visitante (pausable), camara con deriva suave.
Nucleo puro JS entre marcadores CORE-BEGIN/CORE-END: identico
byte a byte al del piloto agro ya positivo (6 rasgos, ley
oculta declarada, mulberry32, ridge cerrado, 240 episodios de
vida en lotes de 20, retenido_ood sellado 120 episodios nunca
vividos). Presupuesto de bytes a igual coste: 14 B en todos
los brazos. Controles a igual coste de bytes (14 B):
constante = pesos cero, control_revuelto = pesos permutados
mismos bytes, base = predecir la media. metrica_secundaria:
tamano de pagina, rasgos de realismo y operaciones de dibujo
por frame; umbral de metrica secundaria declarado: pagina
< 110 KB, >= 38 rasgos de realismo verificables por marcador
en el codigo y >= 2500 operaciones de canvas por frame en
node con stub (150 frames sin errores).
Vista previa privada actualizada: la tarjeta de agro de
web-nueva-wsplang-preview.html pasa a la pagina realista
nueva embebida; sin aplicar al repo. Frase de Antonio en
pagina: «Un modelo estatico de IA esta muerto. Los modelos
de IA nuestros estan vivos.» Slogan: «Tecnologia para
mejorar la vida de todos».

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, con umbral_numerico en cada clausula:
1. Pagina existe, sin red (0 http/https/src= salvo enlace
   GitHub declarado), canvas, proyeccion 3D yaw/pitch
   arrastrable, deslizadores de 6 rasgos, boton vivir 20
   episodios, demo automatica al abrir, pesos visibles que
   se mueven.
2. Realismo: >= 38 rasgos presentes por marcador y >= 2500
   operaciones de canvas/frame, 150 frames sin errores en
   node con stub de DOM/canvas.
3. Nucleo identico pagina==node (extraccion por marcadores,
   hash igual al piloto anterior) y en node: R2 sellado
   aprendiz >= 0,80, MAE <= 0,08, revuelto R2 <= aprendiz
   - 0,30, constante R2 <= 0,10 (mismas cifras que antes:
   el realismo no maquilla nada).
4. Pesos cambian entre lotes: distancia > 0,01.
5. Determinismo 2/2 en node (mismas cifras exactas).
6. Pagina < 110 KB; regeneracion byte-identica; bytes=14 e
   I declarados en results.json.
7. Vista previa actualizada: tarjeta invernadero realista
   y pagina embebida identica a la del parche (relectura).
PARCIAL si cruzan 1, 2 y 3 pero no todo. NEGATIVO en otro
caso. Veredicto honesto (veredicto). Riesgos: datos
simulados declarados, ley lineal construida, rasgos dados,
render propio sin WebGL ni texturas fotograficas, sin
captura en navegador real, parche no aplicado hasta cierre
187. Siguiente pieza sin encolar: aplicar al cierre 187 y
avisar a Antonio.
