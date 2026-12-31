# Lateral gaming 3D muy alta calidad web (2026-12-31)

Antonio el 2026-12-31: «grafico piloto gaming ha de ser 3D y de
muy alta calidad». Pregunta: puede la pagina del piloto gaming
pasar de la escena plana actual a WebGL real de muy alta calidad
(iluminacion por pixel, especular, luz hemisferica, niebla,
gamma, texturas procedurales de hierba/piedra/madera/lava,
antialiasing DPR hasta 2, sombras suaves, emisivos, halos,
arena circular con runas, castillo con torres y tejados conicos,
banderas ondeantes, heroe con armadura espada y escudo que se
mueve y ataca, NPC jefe adaptativo con cuernos aura y barra de
vida, esbirros que persiguen segun agresividad, proyectiles con
estela segun precision, cristales y cofres segun recursos,
grietas de lava y tormenta segun riesgo, arboles, antorchas con
cono de luz, particulas magicas, holograma de los 7 pesos,
demo en marcha al abrir) conservando exactamente el mismo
nucleo ya medido (7 pesos, 14 bytes, ridge cerrado, datos
simulados declarados) y las mismas cifras selladas, verificado
en node con el nucleo identico al de la pagina.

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
parche/docs/libro/piloto-gaming-3d.html. WebGL propio
sin librerias ni CDN, shaders con iluminacion por pixel,
texturas procedurales en el fragmento (hierba con ruido,
piedra con ladrillos y musgo, madera con vetas, lava que
fluye, cristal con fresnel, armadura metalica, cielo
degradado con sol luna y estrellas segun riesgo),
geometria por cajas/cilindros/esferas/conos con normales,
camara orbital arrastrable con zoom rueda y giro automatico
hasta tocar. Escena obediente a rasgos y prediccion:
agresividad = esbirros y velocidad de persecucion,
exploracion = radio de patrulla del heroe y antorchas,
precision = proyectiles certeros con estela, velocidad =
ritmo de movimiento, recursos = cristales y cofres,
riesgo = lava, tormenta y oscuridad; la prediccion manda
en el tamano y aura del jefe NPC y su barra de vida.
Demo en marcha al abrir: el modelo vive episodios solo y
reescribe sus pesos. Fallback declarado si no hay WebGL.
Nucleo puro JS entre marcadores CORE-BEGIN/CORE-END:
identico al core.js de pilotos categorias (gaming: 6
rasgos, ley oculta declarada, mulberry32, ridge cerrado,
240 episodios de vida en lotes de 20, retenido_ood sellado
120 episodios nunca vividos). Presupuesto de bytes a igual
coste: 14 B en todos los brazos. Controles a igual coste
de bytes (14 B): constante = pesos cero, control_revuelto
= pesos permutados mismos bytes, base = predecir la media.
metrica_secundaria: tamano de pagina y rasgos de calidad
presentes; umbral de metrica secundaria declarado: pagina
< 120 KB y >= 32 rasgos de calidad verificables por
marcador en el codigo.
Vista previa privada actualizada: la tarjeta de gaming de
web-nueva-wsplang-preview.html pasa a la pagina nueva
embebida; sin aplicar al repo. Frase de Antonio en pagina:
«Un modelo estatico de IA esta muerto. Los modelos de IA
nuestros estan vivos.» Slogan: «Tecnologia para mejorar la
vida de todos».

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, con umbral_numerico en cada clausula:
1. Pagina existe, sin red (0 http/https/src= salvo enlace
   GitHub declarado), WebGL con shaders, camara orbital
   arrastrable, deslizadores de 6 rasgos, boton vivir 20
   episodios, pesos visibles que se mueven, demo en marcha
   al abrir (setInterval activo sin pulsar).
2. Calidad: >= 32 rasgos presentes por marcador (webgl,
   antialias-dpr, iluminacion-pixel, especular,
   hemisferica, niebla, gamma, textura-hierba,
   textura-piedra, textura-madera, lava, cristal,
   armadura, emisivos, halos, sombras-suaves, cielo,
   sol-halo, luna, estrellas, nubes, arena-runas,
   castillo, torres, banderas, heroe, espada, escudo,
   jefe-npc, cuernos, aura, barra-vida, esbirros,
   proyectiles, estelas, cristales, cofres, arboles,
   antorchas, particulas, holograma-pesos,
   fallback-webgl, demo-en-marcha).
3. Nucleo identico pagina==core.js pilotos (hash) y en node:
   R2 sellado aprendiz >= 0,80, MAE <= 0,08, revuelto R2 <=
   aprendiz - 0,30, constante R2 <= 0,10 (mismas cifras que
   antes: la calidad no maquilla nada).
4. Pesos cambian entre lotes: distancia > 0,01.
5. Determinismo 2/2 en node (mismas cifras exactas).
6. Pagina < 120 KB; regeneracion byte-identica; bytes=14 e
   I declarados en results.json; frames render >= 30 sin
   errores con GL simulado y vertices/frame > 20000.
7. Vista previa actualizada: tarjeta gaming y pagina
   embebida identica a la del parche (relectura).
PARCIAL si cruzan 1, 2 y 3 pero no todo. NEGATIVO en otro
caso. Veredicto honesto (veredicto). Riesgos: datos
simulados declarados, ley lineal construida, rasgos dados,
WebGL propio sin texturas fotograficas, parche no aplicado
(web publica puede seguir sin esta pagina).
Siguiente pieza sin encolar: aplicar y avisar a Antonio.
