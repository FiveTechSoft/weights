# Lateral mundo 3D graficos mucho mejores web (2026-12-31)

Antonio el 2026-12-31: «mejora en mucho los graficos del
mundo 3D». Pregunta: puede la pagina del mundo 3D ganar
mucho realismo visual (cielo al atardecer con sol y nubes,
montanas y niebla atmosferica, edificios con ventanas
encendidas balcones toldos rotulos y azoteas con depositos
y antenas, calles con marcas pasos de cebra y aceras,
farolas con halo, coches con faros en marcha, arboles con
copa, parque, sombras proyectadas, oclusion en bases,
agente con estela, meta con columna de luz, pajaros,
particulas, camara orbital automatica arrastrable con zoom
y demo en marcha al abrir) conservando el mismo nucleo
aprendido ya medido (ciudad 24x24, 10 pesos, ridge cerrado
tras cada episodio, sin gradientes), verificado en node
con el nucleo identico al de la pagina.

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
parche/docs/libro/mundo3d-calidad.html. Canvas 2D con
proyeccion 3D propia (yaw/pitch arrastrables, perspectiva,
ordenacion por profundidad) y render por capas: cielo
degradado atardecer, sol con halo, nubes en deriva,
montanas con niebla, edificios con fachada ventanas
encendidas balcones toldos rotulos azotea deposito antena,
calles asfalto marcas cebra aceras bordillo, farolas halo,
coches con faros y pilotos en marcha, arboles copa y
tronco, parque con fuente, sombras proyectadas, oclusion
en bases, agente con estela, meta columna de luz pulsante,
pajaros, particulas de polvo, camara orbital automatica
hasta arrastrar, rueda zoom, demo en marcha al abrir
viviendo episodios sola; sin librerias ni CDN. Nucleo puro
JS entre marcadores CORE-BEGIN/CORE-END identico al nucleo
ya positivo de calidad-mundo3d (24x24, 10 pesos, 600
episodios de vida, retenido_ood sellado 80 episodios nunca
vividos, semillas nuevas).
Presupuesto de bytes a igual coste: 20 B en todos los brazos
(10 pesos float16). Brazos de comparacion: aprendiz,
constante = pesos cero, control_revuelto = pesos permutados
mismos bytes, a mano = base dada. Controles a igual coste:
revuelta, apagada (cero) y constante declarados.
metrica_secundaria: tamano de pagina y rasgos de realismo;
umbral de metrica secundaria declarado: pagina < 90 KB y
>= 20 rasgos de realismo verificables por marcador.
Vista previa privada actualizada: tarjeta Mundo 3D de
web-nueva-wsplang-preview.html pasa a la pagina nueva
embebida; sin aplicar al repo. Frase de Antonio: «Un modelo
estatico de IA esta muerto. Los modelos de IA nuestros
estan vivos.» Slogan: «Tecnologia para mejorar la vida de
todos». Ningun referente externo de calidad nombrado.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, con umbral_numerico en cada clausula:
1. Pagina existe, sin red (0 http/https/src= salvo enlace
   GitHub declarado), canvas, proyeccion 3D arrastrable,
   demo en marcha al abrir, pesos visibles que se mueven.
2. Realismo: >= 20 rasgos presentes por marcador (cielo,
   sol, nubes, montanas, niebla, ventanas, balcones, toldos,
   rotulos, azoteas, depositos, antenas, marcas, cebra,
   aceras, farolas, coches faros, arboles, parque, sombras,
   oclusion, estela, columna luz, pajaros, particulas,
   camara orbital, zoom).
3. Nucleo identico pagina==node (hash) y en node sellado:
   aprendiz >= 90% llega, cero <= 10%, revuelto <= 10%,
   0 ilegales.
4. Pesos cambian entre generaciones: distancia > 0,01.
5. Determinismo 2/2 en node (mismas cifras exactas).
6. Pagina < 90 KB; regeneracion byte-identica; bytes=20 e
   I declarados en results.json.
7. Vista previa actualizada: tarjeta Mundo 3D calidad y
   pagina embebida identica a la del parche (relectura).
PARCIAL si cruzan 1, 2 y 3 pero no todo. NEGATIVO en otro
caso. Veredicto honesto (veredicto). Riesgos: ciudad de
juguete, rasgos dados, voraz a 1 paso, render 3D propio
sin WebGL ni texturas fotograficas, parche no aplicado
hasta cierre 187 (web publica no lo presenta aun).
Siguiente pieza sin encolar: aplicar al cierre 187 y avisar
a Antonio.
