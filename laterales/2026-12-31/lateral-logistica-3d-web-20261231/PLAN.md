# Lateral logistica puerto 3D alta calidad web (2026-12-31)

Antonio el 2026-12-31: «graficos de Piloto Logistica — el
puerto que anticipa en 3D y de alta calidad». Pregunta: puede
la pagina del piloto logistico pasar de 2D a un puerto 3D de
alta calidad (cielo atardecer, mar con olas y reflejos, barco
portacontenedores con casco puente y contenedores, gruas
portico STS que mueven contenedores, pilas de contenedores de
colores con corrugado, camiones con remolque, reach stacker,
farolas, gaviotas, faro, niebla de profundidad, sombras,
viento visible y turno de noche con focos) conservando
exactamente el mismo nucleo de aprendizaje ya medido (7 pesos,
14 bytes, ridge cerrado, datos simulados declarados) y las
mismas cifras selladas, verificado en node con el nucleo
identico al de la pagina, y con demo en marcha al abrir.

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
parche/docs/libro/piloto-logistica-3d.html. Canvas 2D con
proyeccion 3D propia (yaw/pitch arrastrables, perspectiva,
ordenacion por profundidad, zoom rueda) y render de alta
calidad por capas: cielo degradado atardecer con sol bajo y
nubes, montanas y skyline portuario con niebla, mar con olas
animadas estelas y reflejos del sol y las luces, muelle de
hormigon con marcas bollards y defensas, barco
portacontenedores (casco con proa, linea de flotacion,
superestructura puente con ventanas, chimenea, contenedores
apilados en cubierta), tres gruas portico STS con patas
pluma tirantes cabina y spreader que baja sube y desplaza un
contenedor de verdad entre barco y muelle, pilas de
contenedores de colores con corrugado y puertas, camiones
con cabina remolque ruedas que giran y faros que circulan
segun la congestion predicha, reach stacker, farolas con
halo, faro con haz giratorio, gaviotas en vuelo, banderas y
olas segun viento, focos y ventanas segun turno de noche,
cola de barcos en espera en el horizonte segun el rasgo,
sombras suaves; sin librerias ni CDN. Demo en marcha al
abrir: el modelo vive episodios solo y reescribe sus pesos.
Nucleo puro JS entre marcadores CORE-BEGIN/CORE-END: identico
al core.js de pilotos categorias (logistica: 6 rasgos, ley
oculta declarada, mulberry32, ridge cerrado, 240 episodios
de vida en lotes de 20, retenido_ood sellado 120 episodios
nunca vividos). Presupuesto de bytes a igual coste: 14 B en
todos los brazos. Controles a igual coste de bytes (14 B):
constante = pesos cero, control_revuelto = pesos permutados
mismos bytes, base = predecir la media. metrica_secundaria:
tamano de pagina y rasgos de calidad presentes; umbral de
metrica secundaria declarado: pagina < 90 KB y >= 18 rasgos
de calidad verificables por marcador en el codigo.
Vista previa privada actualizada: la tarjeta de logistica de
web-nueva-wsplang-preview.html pasa a la pagina 3D nueva
embebida; sin aplicar al repo. Frase de Antonio en pagina:
«Un modelo estatico de IA esta muerto. Los modelos de IA
nuestros estan vivos.» Slogan: «Tecnologia para mejorar la
vida de todos».

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, con umbral_numerico en cada clausula:
1. Pagina existe, sin red (0 http/https/src= salvo enlace
   GitHub declarado), canvas, proyeccion 3D yaw/pitch
   arrastrable, deslizadores de 6 rasgos, boton vivir 20
   episodios, pesos visibles que se mueven, demo en marcha
   al abrir (setInterval activo sin pulsar).
2. Calidad: >= 18 rasgos presentes por marcador (cielo,
   nubes, mar-olas, reflejos, barco, puente, gruas-sts,
   spreader-mueve, contenedores-corrugado, camiones, ruedas,
   reach-stacker, farolas, faro-haz, gaviotas, viento,
   noche-focos, cola-barcos, sombras, niebla, muelle).
3. Nucleo identico pagina==core.js pilotos (hash) y en node:
   R2 sellado aprendiz >= 0,80, MAE <= 0,08, revuelto R2 <=
   aprendiz - 0,30, constante R2 <= 0,10 (mismas cifras que
   antes: la calidad no maquilla nada).
4. Pesos cambian entre lotes: distancia > 0,01.
5. Determinismo 2/2 en node (mismas cifras exactas).
6. Pagina < 90 KB; regeneracion byte-identica; bytes=14 e
   I declarados en results.json.
7. Vista previa actualizada: tarjeta logistica 3D y pagina
   embebida identica a la del parche (relectura).
PARCIAL si cruzan 1, 2 y 3 pero no todo. NEGATIVO en otro
caso. Veredicto honesto (veredicto). Riesgos: datos
simulados declarados, ley lineal construida, rasgos dados,
render 3D propio sin WebGL ni texturas fotograficas, parche
no aplicado (web publica puede seguir sin esta pagina).
Siguiente pieza sin encolar: aplicar y avisar a Antonio.
