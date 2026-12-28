# Lateral offset paciencia/reinicios: nombres <-> offset (2026-12-28)

Antonio ordenó el 2026-12-28 "push y continua". Siguiente pieza
propuesta tras offset iterado POSITIVO 4/4 en el brazo principal
(delta=[0,3,3,6], nivel 3 92,50%, pero mínimo de semilla 25,0% por
1/10 óptimo local nombres/offset) y PARCIAL en el secundario
(delta=[2,5,1,4], nivel 3 73,24%, mínimo 7,7%): la guarda estricta
de rollback protege, pero también detiene rondas que no mejoran
validación y podrían desatascar la siguiente; sin rollback el
secundario llegó a 81,72%. Pregunta: ¿paciencia acotada más
reinicios deterministas con offsets rotados por contexto rescatan
el mínimo de semilla y el brazo sin ancla, a igual vida y bytes,
sin convertir la guarda en aceptación ciega?

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit ni push, nada_encolado, repo weights
intacto, sin tocar roadmap, MCP del repo,
tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, más server_info y
round_status de solo lectura como trabajo real; fricción o
mejora que el uso revele se anota en INFORME.md sin modificar
el repo. Checkpoint: results.json. Presupuesto CPU segundos:
una corrida de 2 brazos x 10 semillas y repetición de
determinismo del brazo principal.

## Mundo y deriva declarados

Mismo mundo que modelo mayor, deriva doble y offset iterado:
96 símbolos (12 valores x 8 alias), 4 contextos z=0..3, niveles
1-3, ruido 5%. Ley del padre, no dada al artefacto: nivel 1
clase = (v[x] + (1+z)*v[y]) mod 12; nivel 2 compone A + 2B
mod 12; nivel 3 compone C + 2D mod 12. Vida del padre 4800
experiencias por nivel. Artefacto del padre idéntico al modelo
mayor: fase descubierta sin backprop, E dim2 int8, coseno +
offset por contexto, tablas de composición nivel 2 y 3 heredadas
congeladas, 398 B que viajan (presupuesto de bytes a igual coste;
la adaptación local del heredero no viaja, misma convención).

Heredero: deriva de nombres 32 símbolos permutados MAS deriva del
offset de contexto delta[z] clases según z; coeficientes niveles
2 y 3 con la ley del padre.
- Brazo principal: delta = [0, 3, 3, 6], el POSITIVO 92,50% con
  mínimo 25,0%.
- Brazo secundario (metrica_secundaria en origen, aquí también
  entra en la puerta porque la pieza nace de su PARCIAL):
  delta = [2, 5, 1, 4], ningún contexto intacto.
Vida escasa del heredero, igual en todos los comparadores: sonda
nivel 1 de 2400 (1800 asignar / 600 validar), sonda nivel 2 de
900 (600 asignar / 300 validar) y sonda nivel 3 de 900 (600/300).
Es la única vida nueva; paciencia y reinicios gastan cómputo
local, no vida ni bytes que viajan, y ese cómputo se registra.
retenido_ood: nivel 1 parejas nunca vividas (1/4 apartadas) x 4
contextos; nivel 2 y 3, 2000 prompts nunca vividos por semilla y
nivel, verdad bajo la ley y los nombres del heredero. Azar 8,3%.
Semillas 0..9, medias y mínimos. Interrogatorio semilla 7.

## Candidato declarado: paciencia 2 + 4 reinicios rotados

Punto de partida común idéntico a offset iterado: nombres
re-etiquetados con offsets heredados (mismo algoritmo, rollback a
identidad si no mejora en validación nivel 1). Trayectoria de
ascenso por coordenadas, hasta 8 rondas, parada si validación
nivel 1 >= 93% (techo del ruido 5%):
1. Offset: re-estima offsets por contexto desde sonda nivel 1
   asignar dadas las filas actuales (media circular de fase
   frente a clase, E y prototipos congelados).
2. Nombres: re-etiqueta filas con los offsets nuevos, mismo
   algoritmo arrancando de las filas actuales.
3. Paciencia: se guarda la mejor foto (filas + offsets) por
   validación nivel 1. Una ronda que no mejora estrictamente la
   mejor validación no revierte al instante: se acepta como paso
   exploratorio hasta 2 rondas consecutivas sin mejora; si la
   tercera tampoco mejora, la trayectoria para y revierte a la
   mejor foto. Mejora estricta resetea la paciencia.
Reinicios: 4 trayectorias deterministas. La trayectoria r
(r=0..3) arranca re-etiquetando nombres desde las filas comunes
bajo los offsets heredados rotados r contextos
(offsets[(z+r) mod 4] en el contexto z; r=0 es el arranque de
offset iterado) y después itera como arriba. Selección final
solo por validación nivel 1 de la mejor foto de cada trayectoria
(empate: r menor); el retenido OOD no selecciona nada.
Resuelto nombres<->offset, detección de peldaños de abajo arriba
como antes: valida tabla nivel 2 (300); si < 85% re-elabora solo
esa tabla por mayoría desde asignar (600), rollback si no mejora;
igual nivel 3. Se registran trayectoria elegida, rondas totales,
pasos exploratorios, reversiones a mejor foto y peldaños
re-elaborados: especificidad y coste son parte de la puerta.

Comparadores, misma vida escasa del heredero:
- iterado_anterior: guarda estricta de offset iterado (ronda
  aceptada solo si validación mejora, si no rollback y parada,
  máximo 6 rondas); debe reproducir 92,50% / 73,24% nivel 3.
- paciencia_sola: trayectoria r=0 con paciencia 2, sin reinicios.
- reinicios_sola: 4 reinicios rotados con guarda estricta
  (máximo 6 rondas por trayectoria), sin paciencia.
- sin_rollback: 6 rondas fijas aceptadas siempre, sin guarda.
- una_pasada: método anterior a iterar (nombres, offset una vez
  si valida < 85% con rollback, luego peldaños).
- todo: re-elaborar todo desde la vida escasa del heredero.
- barajado (control_revuelto): candidato con los offsets finales
  rotados un contexto (z -> z+1); si paciencia/reinicios son
  decorativos, rotar el offset no debe doler.
- constante: clase de reserva nivel 3.
Rechazo fuera de mundo 100% exigido, cero alucinación.
Supervivencia energía 20/+1/-3 sobre retenido nivel 3 y dolores
por 100, metrica secundaria derivada como antes, con umbral
declarado dolores <= 15/100 en el principal (cláusula 1 vía
nivel 3 >= 90%) y dolores <= 15/100 en el secundario (cláusula 2
vía nivel 3 >= 85%).

## Puerta (declarada antes, no se mueve; ambos brazos)

POSITIVO si todo, umbral_numerico en cada cláusula, medias y
mínimos de 10 semillas salvo rechazo:
1. Principal: candidato retenido_ood nivel 3 >= 90%, nivel 2
   >= 90%, nivel 1 >= 92%, mínimo de semilla nivel 3 >= 50% y
   supervivencia >= 90% (rescata el óptimo local sin perder la
   media del POSITIVO anterior).
2. Secundario: candidato nivel 3 >= 85%, nivel 2 >= 85%, nivel 1
   >= 88%, mínimo de semilla nivel 3 >= 50% y supervivencia
   >= 90% (cruza el PARCIAL 73,24% y el sin_rollback 81,72%).
3. Paciencia+reinicios pagan y son específicos: candidato >=
   iterado_anterior + 5 puntos nivel 3 en el secundario y >=
   iterado_anterior - 2 en el principal; candidato >=
   paciencia_sola - 2 y >= reinicios_sola - 2 en ambos brazos
   (la combinación no estorba a sus piezas); barajado <= 25%
   nivel 3 en ambos; candidato >= todo - 5 nivel 3 en ambos;
   peldaños nivel 2/3 re-elaborados media <= 1,0 en ambos.
4. Bytes <= 1536; constante <= 25% en ambos; rechazo fuera de
   mundo 100%.
PARCIAL si nivel 3 >= 70% en ambos brazos con rechazo 100% y
barajado <= 25% en ambos. NEGATIVO en otro caso. Veredicto
honesto (veredicto); parada declarada (parada): no se ajustan
semillas, vidas, sondas, deriva, ruido, dim, paciencia 2,
reinicios 4, rondas máximas 8/6, techo 93%, umbral de detección
85% ni umbrales tras ver resultados; el brazo principal se repite
una vez para verificar determinismo y cifras idénticas salvo
cpu_seconds.
Riesgos: orden circular de etiquetas, forma factorizada y
rotación dadas, composición por tablas no vectorial, deriva de
offset en un mundo hecho a la medida de la simetría circular,
alias exactos, tres peldaños no son lenguaje, supervivencia
derivada, sondas del heredero declaradas (sin ellas la detección
es ciega), selección entre reinicios por validación de 600 puede
sobreajustar esa sonda, paciencia puede alejarse de la mejor foto
y gastar cómputo x4 sin ganar, re-etiquetado voraz por símbolo no
es óptimo conjunto. Siguiente pieza sin encolar según dónde
rompa: mundo texto con deriva de vocabulario y de ley, deriva
gradual, ley que cambia de forma, o las tres puertas en la
semilla larga si la cadena lo elige.
