# Correccion puzles grandes (2026-12-29)

Retorno y correccion sobre PLAN.md sin mover su puerta.
Principal PARCIAL honesto: Rubik 3x3 aprendiz 100% por
pegatina y estado exacto, Sudoku duro 100% con 24,68
pistas medias, laberinto receta 100%, pero aprendiz de
laberinto con ciclos 67,6% < 80% de la clausula 3:
muestrear completaciones compatibles solo con los muros
vividos no basta, los atajos por muros desconocidos
abiertos al azar sesgan la distancia modal. Controles
cruzaron: revuelto 16,6/8,7/28,5, constante y tabla bajo
umbral en los tres.

Vuelta al ultimo positivo: la correccion del laberinto
perfecto de hoy, donde usar las distancias vividas como
restriccion rescato al aprendiz. Cambio de una sola cosa:
el aprendiz de laberinto usa tambien las 200 distancias
vividas ya generadas en el principal (consultas de vida,
no selladas) como restriccion exacta al completar lo
desconocido. Todo lo demas igual: mismo mundo 12x12 con
30 ciclos extra, mismas semillas, mismo 85% de
adyacencias vividas, mismas 300 preguntas selladas,
mismos controles, Rubik y Sudoku quedan con sus cifras
del principal.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir la correccion,
mas server_info y round_status de solo lectura: mcp.
Checkpoint: results-correccion.json. Presupuesto CPU
segundos: 10 semillas, busqueda local acotada por semilla
declarada en el codigo. Parada declarada: no se ajustan
semillas ni umbrales tras ver resultados; veredicto
honesto. Retorno y correccion: si no cruza, se declara
PARCIAL y no se mueve esta puerta.

## Brazos correccion (declarado antes)

Aprendiz corregido: busca por busqueda local (intercambios
abierto/cerrado entre las adyacencias desconocidas,
manteniendo el numero de abiertos estimado de su vida)
completaciones cuyo mapa reproduce exactas las 200
distancias vividas (objetivo suma de diferencias
absolutas = 0); recoge hasta 20 completaciones
consistentes distintas perturbando y rebuscando, o las de
mejor objetivo si no llega a 0, y responde la distancia
modal sellada entre ellas. Artefacto que viaja: mapa
vivido 66 bytes + 20 completaciones x 40 bits de lo
desconocido = 166 bytes que viajan, contabilidad exacta.
control_revuelto, constante y tabla: los del principal,
mismos bytes que viajan declarados alli (revuelto 66,
tabla 600). Presupuesto de bytes: artefacto corregido
declara 166 bytes que viajan. metrica_secundaria: I del
aprendiz corregido con 166 bytes, alcance = 10.296 pares
/ 166, completaciones consistentes halladas y objetivo
final por semilla; umbral de metrica secundaria
declarado: se reporta con valores > 0, sin cruce en la
puerta salvo clausula 3. Umbral_numerico en cada clausula.
Tareas selladas identicas al principal por semilla:
300 pares nunca preguntados en vida, distancia exacta.
retenido_ood es esa distancia sellada.

## Puerta correccion (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas, con Rubik y
Sudoku del principal:
1. Rubik retenido_ood >= 95% pegatina y >= 90% exacto
   (principal: 100/100).
2. Sudoku retenido_ood >= 95% y pistas medias <= 30
   (principal: 100 con 24,68).
3. Laberinto receta >= 99% (principal 100) y aprendiz
   corregido >= 80% distancia exacta sellada.
4. control_revuelto y constante <= 65% Rubik/Sudoku y
   <= 40% laberinto (principal).
5. tabla que memoriza <= 65% Rubik/Sudoku y <= 40%
   laberinto (principal).
6. I declarada por puzle con bytes que viajan (laberinto
   aprendiz corregido con 166 bytes).
7. alcance/byte y vida declarados.
PARCIAL si cruzan 1, 2 y la receta de 3. NEGATIVO en otro
caso. Veredicto honesto (veredicto). Riesgos: familias
dadas, vida abundante 85% mas 200 distancias vividas,
busqueda local puede no hallar completacion consistente
en alguna semilla y se declara el objetivo alcanzado;
deducir distancia no es navegar con sensores. Siguiente
pieza sin encolar: vida escasa con ciclos y familias
propuestas desde residuos.
