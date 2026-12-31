# Lateral ajedrez web dinamica (2026-12-31)

Antonio el 2026-12-31: «Añade este ejemplo al repo, incluyelo
en la web (libro) y permite que se vea de forma dinamica como
juega consigo mismo. Puede modificar sus pesos de forma
dinamica conforme aprende?» Pregunta: puede el ejemplo de
ajedrez self-play POSITIVO de hoy entrar en repo y libro web
con una pagina dinamica donde se vea jugar contra si mismo y
sus 8 pesos cambien en vivo conforme aprende de sus partidas,
verificado sin tocar la cadena.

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

## Parche preparado (parche/, espejo de rutas del repo, no aplicado)

1. `examples/chess_selfplay.py`: ejemplo del repo, solo
   stdlib (ridge 8x8 por eliminacion gaussiana, sin numpy),
   `--quick` para probar en segundos y modo completo igual
   al lateral POSITIVO (3 generaciones x 200, sellado 40).
2. `docs/ajedrez_selfplay.md`: capitulo del libro, simple a
   complejo, con la respuesta honesta sobre pesos dinamicos:
   si, los 8 pesos se reescriben tras cada partida (ridge en
   formula cerrada sobre posiciones propias acumuladas, sin
   gradientes ni maestro); no son pesos de un LLM grande, es
   la evaluacion lineal miniatura.
3. `scripts/build_book_site.py`: version actualizada del
   parche web-libro POSITIVO de hoy: capitulo ajedrez en el
   manifiesto (seccion 5) y pagina `docs/libro/
   ajedrez-dinamico.html` generada por el propio generador
   (entra en --check de sincronia): tablero animado, juega
   contra si mismo en el navegador (motor JS sin
   dependencias, mismas reglas simplificadas declaradas),
   barras de los 8 pesos actualizandose tras cada partida,
   generaciones, velocidad y pausa. Nivel online nuevo
   honesto: D = corre en el navegador, sin backend.
   Control: la pagina no promete fuerza de motor.

## Verificacion (declarada antes)

- Nucleo JS extraido de la pagina y ejecutado en node:
  self-play 3 generaciones, pesos cambian cada generacion
  (y tras partidas sueltas), 0 jugadas ilegales, sellado
  aprendiz contra aleatorio con semillas nuevas.
- Ejemplo Python --quick dos veces: determinismo identico,
  pesos finales distintos de cero y orden de piezas
  razonable declarado en la puerta.
- Libro: generador sobre copia scratch de fuentes con el
  parche aplicado: genera, --check exit 0, pagina dinamica
  y capitulo presentes, enlaces internos rotos 0; mutar la
  fuente del capitulo -> --check exit 1; regenerar -> 0.
  Control revuelto: manifiesto sin capitulo ajedrez no
  genera la pagina (el parche es lo que la anade).

Retenido_ood sellado: partidas JS con semillas 7000.. nunca
vividas en la verificacion, colores alternados, 20 partidas
aprendiz contra aleatorio; control_revuelto: pesos de piezas
permutados mismos bytes en el ejemplo Python completo ya
medido hoy (75%); constante ya medida hoy (65% vs aleatorio).
Presupuesto de bytes a igual coste: artefacto que viaja =
8 pesos float16 = 16 bytes. metrica_secundaria: puntuacion
JS sellada contra aleatorio; umbral de metrica secundaria
declarado: >= 60%. Umbral_numerico en cada clausula.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo:
1. JS en node: 3 generaciones completan, pesos cambian en
   cada generacion (distancia > 0,01) y tras una partida
   suelta adicional, 0 ilegales.
2. Sellado JS aprendiz contra aleatorio >= 60% (20 partidas,
   semillas 7000..) y metrica secundaria declarada.
3. Python --quick determinista 2/2, pesos no cero, Q > P.
4. Libro scratch: genera con pagina dinamica y capitulo,
   --check 0 -> mutar fuente 1 -> regenerar 0, enlaces
   rotos 0, determinismo byte-identico.
5. I y bytes declarados (16 B, I del lateral de hoy 1562,5
   reutilizado citado, no remedido aqui).
PARCIAL si cruzan 1, 3 y 4 pero no 2. NEGATIVO en otro caso.
Veredicto honesto (veredicto). Riesgos: reglas simplificadas
sin enroque/al paso, voraz 1 jugada, forma de rasgos dada,
fuerza de patio; parche no aplicado hasta cierre 187 (web
publica sigue antigua, vigilancia cada 10 min activa).
Siguiente pieza sin encolar: aplicar parche al cierre 187
junto al web-libro y avisar a Antonio al verse online.
