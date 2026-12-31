# Lateral movilidad calidad grafica web (2026-12-31)

Antonio el 2026-12-31: «mejora mucho los graficos de movilidad,
tienen muy poca calidad». Pregunta: puede la pagina del piloto
de movilidad saltar de canvas 2D plano a WebGL real con
iluminacion por pixel, texturas procedurales en shader,
sombras, niebla atmosferica, materiales emisivos y
antialiasing de alta resolucion, conservando exactamente el
mismo nucleo de aprendizaje ya medido (7 pesos, 14 bytes,
ridge cerrado, datos simulados declarados) y las mismas cifras
selladas, verificado en node con el nucleo identico al de la
pagina y la geometria ejecutada contra un GL simulado que
cuenta vertices y llamadas de dibujo.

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
parche/docs/libro/piloto-movilidad-3d.html. Render WebGL
(antialias, devicePixelRatio hasta 2, depth test, blending)
con shaders propios: iluminacion difusa + especular por
pixel, luz hemisferica, niebla atmosferica, correccion gamma,
texturas procedurales en fragment shader (asfalto con ruido y
juntas, fachadas con reticula de ventanas encendidas por hash,
aceras con losas, cesped), materiales emisivos (ventanas,
faros, pilotos, semaforos, farolas, rotulos), conos de luz
aditivos, reflejos de asfalto mojado y charcos con lluvia,
sombras proyectadas suaves bajo vehiculos y edificios.
Geometria real 3D construida por frame: cajas con normales,
cilindros, esferas suaves, conos y prismas; avenida con
edificios variados balcones locales toldos, arboles con copa
esferica, farolas, semaforos que ciclan y detienen el
trafico, coches con carroceria cabina acristalada ruedas
cilindricas que giran faros pilotos e intermitentes, bus,
peatones articulados, ciclista, nubes, skyline con niebla,
sol bajo con halo, lluvia. Camara yaw/pitch arrastrable con
zoom y deriva automatica hasta tocarla; demo en marcha al
abrir (vive episodios sola reescribiendo pesos). Sin librerias
ni CDN. Si WebGL no esta disponible, mensaje honesto en la
pagina. Nucleo puro JS entre marcadores CORE-BEGIN/CORE-END:
identico byte a byte al del piloto realista ya positivo
(movilidad: 6 rasgos, ley oculta declarada, mulberry32, ridge
cerrado, 240 episodios de vida en lotes de 20,
retenido_ood sellado 120 episodios nunca vividos).
Presupuesto de bytes a igual coste: 14 B en todos los brazos.
Controles a igual coste de bytes (14 B): constante = pesos
cero, control_revuelto = pesos permutados mismos bytes,
base = predecir la media. metrica_secundaria: tamano de
pagina, rasgos de calidad presentes y vertices por frame;
umbral de metrica secundaria declarado: pagina < 160 KB,
>= 30 rasgos de calidad verificables por marcador y
>= 20000 vertices por frame en GL simulado.
Vista previa privada actualizada: la tarjeta de movilidad de
web-nueva-wsplang-preview.html pasa a la pagina de alta
calidad embebida; sin aplicar al repo en este lateral
(sin_push; la aplicacion publica la decide el agente
principal). Frase de Antonio en pagina: «Un modelo estatico
de IA esta muerto. Los modelos de IA nuestros estan vivos.»
Slogan: «Tecnologia para mejorar la vida de todos».

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, con umbral_numerico en cada clausula:
1. Pagina existe, sin red (0 http/https/src= salvo enlace
   GitHub declarado), canvas WebGL antialias, camara
   yaw/pitch arrastrable con zoom, deslizadores de 6 rasgos,
   boton vivir 20 episodios, pesos visibles que se mueven,
   demo en marcha al abrir.
2. Calidad: >= 30 rasgos de calidad presentes por marcador
   (webgl, antialias-dpr, iluminacion-pixel, especular,
   hemisferica, niebla, gamma, textura-asfalto,
   textura-fachada, textura-acera, emisivos, conos-luz,
   reflejos-mojado, sombras-suaves, esferas-suaves,
   cilindros, balcones, locales, toldos, arboles,
   farolas-halo, semaforos, ruedas, faros, pilotos,
   intermitentes, bus, peatones, ciclista, nubes, skyline,
   sol-halo, lluvia, charcos, cebra, carril-bici, senales,
   parada-bus, fallback-webgl).
3. Nucleo identico pagina==node (extraccion por marcadores,
   hash igual al piloto anterior) y en node: R2 sellado
   aprendiz >= 0,80, MAE <= 0,08, revuelto R2 <= aprendiz
   - 0,30, constante R2 <= 0,10 (mismas cifras que antes:
   la calidad no maquilla nada).
4. Pesos cambian entre lotes: distancia > 0,01.
5. Determinismo 2/2 en node (mismas cifras exactas).
6. Pagina < 160 KB; regeneracion byte-identica; bytes=14 e
   I declarados en results.json.
7. Ejecucion en node con DOM y WebGL simulados: >= 30 frames
   sin errores, >= 20000 vertices por frame, demo automatica
   viviendo episodios.
8. Vista previa actualizada: tarjeta movilidad alta calidad
   y pagina embebida identica a la del parche (relectura).
PARCIAL si cruzan 1, 2 y 3 pero no todo. NEGATIVO en otro
caso. Veredicto honesto (veredicto). Riesgos: datos
simulados declarados, ley lineal construida, rasgos dados,
WebGL propio sin texturas fotograficas ni captura en
navegador real en esta VM (runtime verificado con GL
simulado que cuenta vertices; shaders GLSL estandar),
parche no aplicado en este lateral (sin_push).
Siguiente pieza sin encolar: aplicar y avisar a Antonio.
