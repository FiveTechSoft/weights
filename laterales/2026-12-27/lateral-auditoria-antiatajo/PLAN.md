# Lateral auditoría anti-atajo (2026-12-27), puerta declarada antes de medir

Orden de Antonio 2026-12-27 11:44 CET: «Usa agentes y pruebAlo todo»,
sobre la revisión arXiv de hoy (informe en
`~/workspace/research_notes/wsplang-arxiv-20261227/report.md`, pieza 2:
«Emergent Symbols or Reasoning Shortcuts?», arXiv:2612.06114). Fuera de
la cadena, sin tocar la cadena ni la ronda 187, sin commit ni push
(sin_push), nada encolado (nada_encolado), repo intacto: no se toca el
árbol de weights ni `tests/test_wsplang_model_fails.py` ni workflows, y
`data/nanowsp_key.npz` queda intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir; propuesta de mejora en
MCP-PROPUESTA.md si el uso revela algo. Checkpoint: results.json.

## Pregunta

¿Nuestro símbolo elaborado (elaboración POSITIVO 9/9, 99,8%/113 B;
escalera nivel 2 POSITIVO 6/6, 99,8%/185 B) lee la equivalencia o
memoriza el rol del token? arXiv:2612.06114 prueba que acertar puede
ser memorizar el rol de cada token en vez de leer el patrón, y que ni
intercambiar todos los roles lo desenmascara siempre. Auditoría: mismo
aprendiz, artefacto congelado tras la vida, retenido OOD con roles
intercambiados, posiciones permutadas y alias nuevos del mismo código.
Si hay atajo, se dice cuánto del 99,8% sobrevive.

## Mundos y suites (solo en scratch, aprendiz sin cambios)

Aprendiz auditado, idéntico al de las laterales del 2026-12-26: agrupar
por intercambiabilidad de fila (coincidencia >=70% en >=3 compañeros
compartidos, cierre transitivo), tabla código x código por mayoría,
descartar la tabla concreta. No se le da la ley, ni Z12, ni el número
de códigos, ni los alias. Estructura dada declarada: sesgo de
intercambiabilidad y forma factorizada código-pareja, como entonces.
20 semillas en cada suite, azar 8,3%, ruido de vida 5%, evaluación
limpia. Presupuesto de bytes que viaja: máximo 4096 bytes, contados
desde el artefacto empaquetado (cabecera 16 bytes + campos declarados
en las laterales originales). Comidas/dolores por 100 encuentros.

- Suite 1, artefacto original congelado: vida idéntica a elaboración
  (48 símbolos, valor oculto Z12, 4 alias por valor, 1200 experiencias
  sobre el 75% de parejas, held-out 576 parejas nunca vividas).
  Evaluaciones sin vida extra: E0 retenido original; E1 posiciones
  permutadas, pareja (y,x) con la misma verdad (la ley es simétrica,
  pero el aprendiz no lo sabe); E2 sustitución por alias, cada token
  sustituido por otro alias del mismo valor oculto (puede caer en
  pareja vivida; el artefacto no guarda parejas, se declara).
  Escalera igual: vida idéntica a escalera nivel 2 (1200+1200),
  held-out 2000 cuádruplas; E0 original, E1 componentes intercambiadas
  ((u,w),(x,y)) con verdad intercambiada (b+2a) mod 12, E2 posiciones
  dentro de pareja permutadas, E3 sustitución por alias en los 4
  tokens.
- Suite 2, vida con roles fijos (la dura): 48 símbolos partidos en
  L/R de 24, estratificado por construcción (2 alias de cada valor en
  cada lado; el aprendiz no lo sabe). Vida 1200 experiencias solo
  x en L, y en R, sobre el 75% de parejas LxR. Retenido en rol: 144
  parejas LxR nunca vividas. Retenido con roles intercambiados: las
  576 parejas RxL, nunca vividas en ese rol, misma ley simétrica.
  Aquí memorizar el rol del token acierta en rol y debe caer a azar
  intercambiado; leer la equivalencia debería sobrevivir.
- Suite 3, alias nuevos del mismo código: 1 alias por valor (12
  tokens) retenido fuera de la vida; vida 1200 entre los 36 tokens
  conocidos. Cada token nuevo recibe 6 experiencias sonda como x con
  compañeros conocidos (vida de auditoría declarada y contada, 72
  experiencias extra) y se coloca en el código del token conocido cuya
  fila más coincide en compañeros compartidos (argmax, sin umbral
  nuevo). Evaluación: parejas nuevo x conocido, conocido x nuevo y
  nuevo x nuevo nunca vividas, y acierto de colocación (el código
  asignado es el de su valor verdadero). Control sin sondas: token
  nuevo sin colocar, debe caer a azar; declara que sin experiencia no
  hay símbolo que colocar.

## Brazos de comparación

- B3 símbolo original (fila solo como x), el auditado.
- B3-sym: perfil bidireccional (fila y columna: compañero -> clase en
  ambas posiciones), misma agrupación y tabla; variante declarada para
  separar «perfil de rol» de «equivalencia». Solo suite 2.
- B3-symT: B3-sym más respaldo transpuesto de la tabla de códigos
  (si falta (a,b), usar (b,a)); declara la simetría como estructura
  extra dada. Solo suite 2.
- M memorizador de rol: tabla exacta de parejas más copia por fila
  parecida (el B2 relación original); debe ir bien en rol y caer a
  azar con roles intercambiados si la auditoría desenmascara.
- A tabla (base), constante (control constante, mayoría global),
  revuelto (control revuelto/shuffled: clases de la vida barajadas,
  B3 debe caer cerca del azar), pieza apagada (elaboración apagada =
  A tabla cifra a cifra por semilla), estructura dada (códigos =
  valores verdaderos) como techo en suite 1.

## Puerta (declarada antes de medir, no se mueve)

POSITIVO si todo, en media de 20 semillas, umbral numérico principal
90% retenido OOD:
1. Réplica: B3 E0 >= 90% y escalera C E0 >= 90%.
2. Posiciones permutadas: B3 E1 >= 90%; escalera E1 y E2 >= 90%.
3. Sustitución por alias: B3 E2 >= 90%; escalera E3 >= 90%.
4. Alias nuevos: colocación >= 90% de tokens y parejas con token
   nuevo >= 90%; control sin sondas <= 25%.
5. Roles intercambiados (suite 2): B3 >= 90% en RxL.
6. Controles: M memorizador <= 25% en RxL, constante <= 25%,
   revuelto <= 25%, pieza apagada = A cifra a cifra en las 20
   semillas (suite 1 E0 y suite 2 en rol e intercambiado),
   estructura dada >= 90% en suite 1.
7. Bytes que viajan de B3 <= 4096 y <= bytes de A; métrica secundaria
   con umbral: dolores <= 10 por 100 en cada evaluación que cruza el
   90%, y ratio de supervivencia roles-intercambiados/E0 declarado.
PARCIAL si cruzan 1, 2, 3, 4, 6 y 7 pero falla 5: símbolo real dentro
del rol, atado al rol entre roles; se cuantifica cuánto del 99,8%
sobrevive a cada intercambio. NEGATIVO en otro caso. Veredicto honesto
según la puerta literal; parada declarada: no se ajustan umbrales
(70%, >=3, 6 sondas) ni tamaños tras ver resultados; incidentes se
declaran. Riesgos: la ley simétrica hace E1 fácil si la tabla de
códigos sale casi simétrica por ruido bajo; la suite 2 es distribución
nueva no vista en la lateral original, así que fallarla acota el
símbolo, no refuta el 99,8% en su mundo; B3-sym/B3-symT pueden pasar
donde B3 no, y eso es resultado, no rescate: el auditado es B3.

## Límites declarados de antemano

Mundos de alias exactos, como las laterales auditadas; no demuestra
lenguaje ni escala. La auditoría separa equivalencia de rol en este
mundo; un símbolo de lenguaje necesitaría la misma auditoría con alias
parciales y contexto. Siguiente pieza se propone sin encolar nada en
la cadena.
