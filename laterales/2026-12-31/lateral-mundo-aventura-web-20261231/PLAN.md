# Lateral mundo 3D aventura exploracion web (2026-12-31)

Antonio el 2026-12-31: la demo del mundo 3D parece la de
movilidad; usar algo tipo aventura de exploracion (sin
nombrar ninguna referencia externa en los artefactos).
Pregunta: puede la pagina del mundo 3D convertirse en una
aventura de exploracion de ruinas en la selva (exploradora
con mochila y antorcha, templo de piedra con columnas,
escalinatas, idolos y glifos, lianas y palmeras, cascada y
rio, puente de cuerda, trampas rodantes y guardianes en
patrulla, tesoro con columna de luz, antorchas, niebla,
luces de sol entre copas, camara orbital automatica
arrastrable con zoom y demo en marcha al abrir) conservando
el mismo nucleo aprendido ya medido (rejilla 24x24, 10
pesos, ridge cerrado tras cada episodio, sin gradientes),
verificado en node con el nucleo identico al de la pagina.
Los bloques del nucleo se dibujan como muros de templo y
las patrullas como trampas/guardianes; la ley aprendida no
cambia, solo el mundo que se ve.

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
parche/docs/libro/mundo3d-aventura.html. Solo titulo
superior y demo (sin cabeceras sobrantes, como pidio
Antonio). Canvas 2D con proyeccion 3D propia (yaw/pitch
arrastrables, perspectiva, ordenacion por profundidad) y
render por capas: cielo de selva con sol y rayos entre
copas, nubes, volcan y montanas con niebla, templo de
piedra con columnas capiteles escalinata idolo y glifos,
muros con musgo y lianas, palmeras y arboles de selva,
senderos de tierra con losas, rio con cascada y espuma,
puente de cuerda, antorchas con llama, trampas rodantes
de piedra y guardianes en patrulla, exploradora con
mochila coleta antorcha y sombra, tesoro con columna de
luz y destellos, pajaros, mariposas, particulas de polen,
niebla baja, camara orbital automatica hasta arrastrar,
rueda zoom, demo en marcha al abrir viviendo episodios
sola; sin librerias ni CDN. Nombre WSPLang sin guion.
Titular de portada vigente: Mejoran cuanto mas se usan.
Nucleo puro JS entre marcadores CORE-BEGIN/CORE-END
identico al nucleo ya positivo de mundo3d-calidad (24x24,
10 pesos, 600 episodios de vida, retenido_ood sellado 80
episodios nunca vividos, semillas nuevas).
Presupuesto de bytes a igual coste: 20 B en todos los
brazos (10 pesos float16). Brazos de comparacion:
aprendiz, constante = pesos cero, control_revuelto = pesos
permutados mismos bytes, a mano = base dada. Controles a
igual coste: revuelta, apagada (cero) y constante
declarados.
metrica_secundaria: tamano de pagina y rasgos de aventura;
umbral de metrica secundaria declarado: pagina < 90 KB y
>= 24 rasgos de aventura verificables por marcador.
Vista previa privada actualizada: tarjeta Mundo 3D de
web-nueva-wsplang-preview.html pasa a la pagina nueva
embebida y el carrusel de portada la describe como
aventura; sin aplicar al repo. Ningun referente externo
de calidad nombrado en pagina, plan ni informe (grep).

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, con umbral_numerico en cada clausula:
1. Pagina existe, sin red (0 http/https/src= salvo enlace
   GitHub declarado), canvas, proyeccion 3D arrastrable,
   demo en marcha al abrir, pesos visibles que se mueven,
   solo titulo superior (0 cabeceras sobrantes).
2. Aventura: >= 24 rasgos presentes por marcador (selva,
   templo, columnas, escalinata, idolo, glifos, musgo,
   lianas, palmeras, cascada, rio, puente de cuerda,
   antorcha, trampa rodante, guardian, exploradora,
   mochila, tesoro, columna de luz, niebla, rayos de sol,
   pajaros, mariposas, polen, camara orbital, zoom,
   volcan, sendero de losas) y 0 rasgos de ciudad
   (edificios, coches, farolas, cebra, asfalto).
3. Nucleo identico pagina==node (hash) y en node sellado:
   aprendiz >= 90% llega, cero <= 10%, revuelto <= 10%,
   0 ilegales.
4. Pesos cambian entre generaciones: distancia > 0,01.
5. Determinismo 2/2 en node (mismas cifras exactas).
6. Pagina < 90 KB; regeneracion byte-identica; bytes=20 e
   I declarados en results.json.
7. Vista previa actualizada: tarjeta Mundo 3D aventura y
   pagina embebida identica a la del parche (relectura).
PARCIAL si cruzan 1, 2 y 3 pero no todo. NEGATIVO en otro
caso. Veredicto honesto (veredicto). Riesgos: ruina de
juguete, rasgos dados, voraz a 1 paso, render 3D propio
sin WebGL ni texturas fotograficas, parche no aplicado
hasta cierre 187 (web publica no lo presenta aun).
Siguiente pieza sin encolar: aplicar al cierre 187 y
avisar a Antonio.
