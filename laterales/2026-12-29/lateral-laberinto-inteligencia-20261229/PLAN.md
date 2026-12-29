# Lateral laberinto inteligencia (2026-12-29)

Antonio el 2026-12-29 10:32 CET: «laberintos». Escala
comun de hoy: **I = (retenido_ood% - control_revuelto%) /
bytes que viajan x 1000**, mas alcance = combinaciones
deducibles / bytes. Pregunta: la organizacion de un
laberinto perfecto —un arbol que toca todas las celdas sin
ciclos— permite deducir caminos nunca vividos, y un
aprendiz que solo vive parte de los muros puede completar
lo no visto por restriccion, sin trampas.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas.
Parada declarada: no se ajustan semillas ni umbrales tras
ver resultados; veredicto honesto. Retorno y correccion:
si una clausula no cruza, volver al ultimo positivo,
cambiar una cosa con puerta nueva declarada antes en
PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Mundo y brazos (declarado antes)

Laberinto perfecto 10x10: 100 celdas, 180 adyacencias
posibles, pasillos = arbol generador aleatorio (Kruskal
con semilla del mundo), 99 pasillos abiertos y 81 muros.
Todo par de celdas tiene exactamente un camino. Oraculo
del mundo conoce el laberinto; el aprendiz NO: vive el
estado (abierto/muro) del 85% de las adyacencias elegidas
al azar por semilla, como quien ha recorrido y palpado
casi todo, y anota solo eso. Sin trampas: no ve la
semilla ni el 15% restante.

Brazos, mismas preguntas selladas por semilla:
- Receta: semilla y parametros del generador codificados
  en 8 bytes que viajan; regenera el laberinto exacto y
  responde por BFS. Forma de familia dada, limite
  declarado.
- Aprendiz: artefacto = mapa de bits de lo vivido,
  180 bits de estado + cabecera = 26 bytes que viajan.
  Deduce por restriccion de arbol perfecto: un pasillo
  que cerraria un ciclo entre pasillos conocidos es muro
  forzado; una adyacencia cuya ausencia desconectaria lo
  posible es pasillo forzado; itera. Lo aun libre lo
  completa muestreando arboles compatibles con lo vivido
  (200 muestras, Kruskal condicionado) y responde la
  distancia modal. Valores descubiertos de la propia
  vida; familia (arbol perfecto) dada, limite declarado.
- control_revuelto: mismos 26 bytes con los bits de lo
  vivido permutados al azar por semilla (geometria
  barajada, mismo numero de abiertos); mismo procedimiento
  de restriccion y muestreo sobre el mapa revuelto, con
  reparacion declarada si lo revuelto no es compatible
  (se descartan abiertos que crean ciclo en orden dado).
- constante: distancia mediana de consultas vividas.
- Tabla que memoriza: guarda 200 consultas vividas
  (par + distancia, 3 bytes cada una = 600 bytes que
  viajan) y ante pares sellados nunca preguntados
  responde la constante. Bytes declarados a igual
  contabilidad. Presupuesto de bytes: revuelto y aprendiz
  declaran los mismos bytes que viajan.
  metrica_secundaria: alcance = pares de celdas con camino
  deducible (4950) / bytes, muros deducidos por
  restriccion sin verlos, y coste de vida en adyacencias
  vividas; umbral de metrica secundaria declarado: se
  reporta con valores > 0, sin cruce en la puerta salvo
  clausula 5.

Tareas selladas identicas entre brazos por semilla: 300
pares de celdas al azar nunca preguntados en vida;
acierto = distancia de camino exacta. Umbral_numerico
en cada clausula.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas:
1. retenido_ood receta >= 99% distancia exacta sellada.
2. retenido_ood aprendiz >= 90% distancia exacta sellada.
3. control_revuelto y constante <= 40% sellado.
4. tabla que memoriza <= 40% sellado pese a viajar con
   >= 20x los bytes del aprendiz.
5. I de receta y aprendiz y alcance/byte declarados con
   bytes que viajan, vida en adyacencias vividas y muros
   deducidos por restriccion.
PARCIAL si cruzan 1 y 3. NEGATIVO en otro caso. Veredicto
honesto (veredicto). Riesgos: laberinto perfecto 10x10,
familia de arbol dada, aprendiz con 85% de muros vividos
(vida abundante declarada), distancia exacta y no
navegacion con sensores ni laberintos con ciclos o
trampas; esto mide deducir caminos, no orientarse en un
laberinto real desconocido. Siguiente pieza sin encolar:
vida escasa (50% de muros) y laberintos con ciclos donde
la restriccion ya no fuerza, para ver donde rompe.
