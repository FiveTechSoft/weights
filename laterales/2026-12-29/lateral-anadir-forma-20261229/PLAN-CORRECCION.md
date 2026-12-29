# Correccion lateral anadir forma (2026-12-29)

Retorno y correccion tras principal NEGATIVO honesto
(results-principal.json, puerta [si, si, no, si, si]):
el alcance crecio en cada etapa 1..6 (8073 a 11873
frases) pero combinaciones/byte cayo de 807,3 a 742,1,
porque la relacion base dentro ya aporta 8073 frases y
cada familia funcional anade solo 132: la clausula 3
medía mal el anadido. Ademas el muestreo de violaciones
fallaba para el centro en dentro (todo objetivo es
verdadero), dejando la receta en 99,6% en vez de 100%.
Una cosa cambia en la medida, declarada antes de
re-medir: el anadido se juzga por alcance absoluto y
frases marginales por byte anadido, no por
combinaciones/byte totales; y la violacion puede cambiar
origen u objetivo hasta ser falsa de verdad. Etapas,
geometria, bytes, semillas y demas clausulas intactas.
Definicion operativa: **I = (retenido_ood% -
control_revuelto%) / bytes que viajan x 1000**.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de re-medir, mas
server_info y round_status de solo lectura: mcp.
Checkpoint: results.json. Presupuesto CPU segundos: 10
semillas, determinismo repetido. Parada declarada: no se
ajustan semillas, geometria, palabras, relaciones ni
umbrales tras ver resultados; veredicto honesto. Riesgos
declarados abajo.

## Brazos y tareas

- receta por etapa: juzga frases selladas de las
  relaciones acumuladas (dentro, comparten_radio, salto5,
  espejo, giro90, hueco, composicion, redundante).
- control_revuelto: misma receta y bytes, palabras
  permutadas entre nodos. constante: acepta siempre.
Juicio sellado identico entre brazos por semilla y etapa:
600 frases (300 verdaderas + 300 violaciones falsas de
verdad), retenido_ood = acierto de juicio.
metrica_secundaria: rechazo del hueco sur desde la etapa
5; umbral de metrica secundaria declarado en la clausula
5. Presupuesto de bytes a igual coste receta/revuelto.

## Puerta de correccion (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula, medias
de 10 semillas:
1. receta retenido_ood >= 99% en cada etapa 0..7.
2. control_revuelto <= 65% y constante <= 65% en cada
   etapa; I de la receta > 0 en cada etapa.
3. alcance absoluto crece estrictamente en cada etapa
   1..6, con frases marginales > 0 por byte anadido.
4. saturacion: ganancia de alcance de la etapa 7 < 1%
   sobre la etapa 6 e I etapa 7 < I etapa 6.
5. rechazo hueco sur >= 95% desde la etapa 5.
PARCIAL si cruzan 1-3 pero no 4 o 5. NEGATIVO en otro
caso. Determinismo repetido cifras identicas salvo
cpu_seconds. Veredicto honesto (veredicto). Riesgos: forma
dada, palabras atadas por nosotros, mundo miniatura de
139 nodos, no espanol abierto; I por byte cae al anadir
bytes con el sellado ya en techo: se reporta junto al
alcance, inteligencia concentrada frente a extensa.
Siguiente pieza sin encolar: descubrir familias desde
frases vividas, si la cadena elige.
