# Lateral musica viva web (2026-12-31)

Antonio el 2026-12-31: «otro ejemplo puede ser la creacion de
musica por el modelo y conforme el modelo aumenta su inteligencia
gracias a wsplang, la melodia crece acorde, pudiendo seleccionar
emociones, pausas, tiempos que van aprendiendo dinamicamente».
Pregunta: puede una miniatura WSP-Lang crear musica, aprender de
frases vividas reescribiendo sus pesos en vivo, crecer en
complejidad (longitud, pausas, duraciones, segunda voz) conforme
su acierto sellado sube, y responder a emocion, pausa y tempo
seleccionables, verificado sin tocar la cadena?

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 600 maximo.
Parada declarada: no se ajustan semillas ni umbrales tras ver
resultados; veredicto honesto.
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Mundo y aprendiz (forma dada, valores descubiertos)

Ley oculta de frases: el siguiente intervalo diatonico depende
del intervalo previo y de la emocion (alegre, triste, calmo,
tenso); la pausa depende de la posicion en el compas y la
emocion; la duracion (corta/larga) depende del tiempo del compas
y la emocion; el tempo base depende de la emocion. El aprendiz
no conoce la ley: vive frases, acumula ejemplos y reescribe sus
pesos tras cada frase con ridge en formula cerrada (sin
gradientes ni maestro), un bloque de pesos por salida
(intervalo, pausa, duracion) sobre rasgos one-hot
(emocion x intervalo previo, emocion x posicion, emocion x
tiempo). Genera eligiendo la salida de mayor peso.
Curriculo declarado de crecimiento: etapa 0 frase de 4 notas;
etapa 1 de 8 con pausas; etapa 2 de 16 con duraciones y
emocion; etapa 3 de 32 con segunda voz (intervalo armonico
fijo declarado). Se desbloquea la siguiente etapa solo si el
acierto de validacion interna (frases vividas de validacion,
no selladas) cruza 70%. La complejidad crece por curriculo
declarado, no se afirma emergencia espontanea.
Adaptacion a preferencias: el usuario selecciona emocion,
densidad de pausas objetivo y tempo objetivo; tras cada frase
de realimentacion los pesos de sesgo de pausa y tempo se
reescriben hacia el objetivo (actualizacion cerrada), y se
mide si el error baja.

## Parche preparado (parche/, espejo de rutas, no aplicado)

1. `examples/musica_viva.py`: ejemplo solo stdlib, `--quick`.
2. `docs/musica_viva.md`: capitulo del libro, simple a complejo.
3. `docs/libro/musica-viva.html`: pagina dinamica autocontenida
   sin red, audio WebAudio (oscilador), botones de emocion,
   deslizadores de pausa y tempo, reproducir frase, barras de
   pesos moviendose tras cada frase vivida, etapa de
   complejidad visible. Nucleo JS identico en logica al
   verificado en node. Nivel online D: corre en el navegador.
   Control: la pagina declara miniatura, no compositor general.

Retenido_ood sellado: frases selladas con semillas 9000..
nunca vividas, 200 frases por emocion para acierto de
siguiente nota/pausa/duracion; control_revuelto: pesos
permutados mismos bytes; constante: salida mas frecuente.
Presupuesto de bytes a igual coste: artefacto que viaja =
pesos float16 contados en results.json. metrica_secundaria:
acierto sellado de pausa; umbral de metrica secundaria
declarado: >= 70%. Umbral_numerico en cada clausula.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo:
1. Aprendizaje: acierto sellado de siguiente intervalo tras
   200 frases vividas >= 70% y >= 30 puntos sobre pesos cero/
   constante y sobre control_revuelto mismos bytes.
2. Pausas y duraciones: acierto sellado de pausa >= 70%
   (metrica secundaria) y de duracion >= 65%.
3. Emocion: las frases generadas por emocion difieren en la
   direccion de la ley en al menos 3 de 4 estadisticos
   declarados (intervalo medio alegre > triste, pausas calmo
   > tenso, tempo tenso > calmo, duraciones largas triste >
   alegre).
4. Crecimiento: las 4 etapas se desbloquean en orden, notas
   por frase 4 -> 8 -> 16 -> 32 monotono, capas anadidas
   (pausas, duraciones, segunda voz) y acierto sellado de la
   etapa final >= 70%.
5. Adaptacion: tras 20 frases de realimentacion, el error de
   densidad de pausas y de tempo frente al objetivo baja
   >= 50% respecto al inicial, y los pesos cambian tras cada
   frase (distancia > 0).
6. Pagina: nucleo JS en node reproduce el acierto sellado
   dentro de 5 puntos del Python, determinismo identico 2/2,
   pagina autocontenida sin red con audio y controles.
7. I y bytes declarados en results.json.
PARCIAL si cruzan 1, 4 y 6 pero no alguna de 2, 3, 5.
NEGATIVO en otro caso. Veredicto honesto (veredicto).
Riesgos: ley y rasgos dados, valores descubiertos; miniatura
diatonica, no musica abierta ni gusto medido; emocion como
condicion de la ley, no sentimiento; parche no aplicado hasta
cierre 187 (web publica sigue antigua, aviso cada 10 min).
Siguiente pieza sin encolar: aplicar parche al cierre 187
junto al web-libro y avisar a Antonio al verse online.
