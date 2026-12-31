# Lateral mundo 3D web autoaprendizaje (2026-12-31)

Antonio el 2026-12-31: «podriamos crear un ejemplo de
wsplang para la web del repo en el que se genere un mundo
3D tipo GTA 6 y que use un modelo que auto aprenda segun
se interactua con el, actualizando pesos dinamicamente
usando wsplang ?» Pregunta: puede una miniatura 3D jugable
en la web mostrar un agente que vive episodios en una
ciudad voxel, reescribe sus pesos tras cada episodio con
formula cerrada (ridge, sin gradientes ni maestro) y
mejora en episodios sellados nunca vividos, verificado sin
tocar la cadena. Honesto: no es GTA real ni un LLM grande;
es una ciudad de juguete 12x12 con edificios, trafico y
metas, y 6 pesos de evaluacion lineal.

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

Ciudad rejilla 12x12: edificios (bloquean), calles,
coches de trafico que se mueven por carriles fijos y
penalizan, meta (recogida). Agente voraz a 1 paso: puntua
cada celda vecina con 6 rasgos dados (distancia a la meta,
choque con edificio, trafico, calle, revisita, borde) por
6 pesos. Pesos iniciales cero: elige al azar entre empates.
Vida: 300 episodios con semillas 1000.., epsilon 0,25,
maximo 80 pasos; tras cada episodio reescribe los 6 pesos
con ridge en formula cerrada sobre sus propias
transiciones (rasgos -> retorno obtenido), sin gradientes
ni maestro. Eso es la actualizacion dinamica de pesos que
se ve en la pagina: barras moviendose episodio a episodio.

Retenido_ood sellado: 60 episodios semillas 9000.. nunca
vividos, epsilon 0, metas y trafico nuevos. Controles:
control_revuelto = pesos finales permutados mismos bytes;
constante = pesos cero (azar); base dada = pesos a mano
declarados antes. Presupuesto de bytes a igual coste:
artefacto que viaja = 6 pesos float16 = 12 bytes.
metrica_secundaria: pasos medios sellados del aprendiz;
umbral de metrica secundaria declarado: <= 45 pasos.
Umbral_numerico en cada clausula.

## Parche preparado (parche/, espejo de rutas, no aplicado)

1. `examples/mundo3d_selfplay.py`: solo stdlib, `--quick`.
2. `docs/mundo3d_selfplay.md`: capitulo del libro.
3. `docs/libro/mundo3d-dinamico.html`: pagina autocontenida
   canvas isometrico 3D jugable: WASD/flechas mueven al
   jugador, clic pone meta, el agente aprende en vivo y
   las barras de pesos se mueven; nivel online D (corre en
   el navegador, sin backend). Nucleo JS identico al
   verificado en node.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo:
1. Sellado aprendiz exito >= 60% (60 episodios) y mejora
   >= 25 puntos sobre pesos cero.
2. Revuelto <= aprendiz - 15 puntos; constante = cero.
3. Pesos cambian tras episodios (distancia > 0,01 entre
   generaciones) y 0 movimientos ilegales (nunca atraviesa
   edificio; choque = quedarse y penalizacion).
4. JS en node: mismo nucleo, aprende y sellado >= 50%.
5. Python --quick determinista 2/2; pagina sin red,
   determinismo de regeneracion si aplica.
6. I y bytes declarados: 12 B, I = (exito - revuelto)/12*1000.
PARCIAL si cruzan 1 y 3 pero no 2 o 4. NEGATIVO en otro
caso. Veredicto honesto (veredicto). Riesgos: rasgos dados
con valores descubiertos, voraz 1 paso, ciudad de juguete
no GTA, trafico simple; parche no aplicado hasta cierre
187 (web publica sigue antigua, vigilancia activa).
Siguiente pieza sin encolar: aplicar al cierre 187 junto
al web-libro y avisar a Antonio al verse online.
