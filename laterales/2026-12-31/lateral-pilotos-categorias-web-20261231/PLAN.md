# Lateral pilotos por categoria en la web (2026-12-31)

Antonio el 2026-12-31: «creamos esas webs como paginas de
la web del repo ? Puedes hacer un piloto real para cada
una de ellas en sus webs y explicarlo e indicarlo desde
cada pdf ? convenzamos con hechos». Categorias: movilidad,
logistica, agro y gaming. Pregunta: puede cada categoria
tener una pagina dinamica de la web del repo con un piloto
que vive episodios (datos simulados declarados, no datos
reales de calle/puerto/invernadero/jugadores), reescribe
sus pesos tras cada episodio con formula cerrada (ridge,
sin gradientes ni maestro, sin hardware costoso) y mejora
en episodios sellados nunca vividos frente a pesos cero y
pesos revueltos de los mismos bytes, verificado sin tocar
la cadena. Los 4 PDF de Mision Andalucia se actualizan con
el enlace e indicaciones del piloto y el slogan nuevo de
Antonio: «Tecnologia para mejorar la vida de todos».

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

## Diseno declarado (mismo nucleo, 4 mundos)

Cada piloto: 6 rasgos dados en [0,1], salida continua en
[0,1] generada por una ley oculta declarada en el codigo
(pesos verdaderos + ruido pequeno, RNG mulberry32 con
semilla fija, identico en Python y JS). Modelo: 6 pesos +
sesgo = 7 numeros; artefacto que viaja = 14 bytes float16.
Vida: 240 episodios (semillas de vida), tras cada lote de
20 reescribe los pesos con ridge en formula cerrada sobre
todo lo vivido. Retenido_ood sellado: 120 episodios con
semillas nunca vividas. Controles a igual coste de bytes:
control_revuelto = pesos finales permutados mismos bytes;
constante = pesos cero (predice 0); base dada = predecir la
media de la vida. Metrica: R2 sellado y MAE sellado.
metrica_secundaria: MAE sellado del aprendiz.
umbral de metrica secundaria declarado: <= 0,08 en las 4.
Umbral_numerico en cada clausula. Presupuesto de bytes a
igual coste: 14 B en los 4 pilotos.

Pilotos (rasgos -> salida, todo simulado y declarado):
1. Movilidad: hora punta, lluvia, evento, obras, flujo
   previo, bus retrasado -> congestion del corredor.
2. Logistica: barcos, camiones, gruas libres, viento,
   contenedores, turno noche -> cuello de botella puerto.
3. Agro: temperatura, humedad, sol, viento, suelo seco,
   dias sin riego -> necesidad de riego del invernadero.
4. Gaming: agresividad, exploracion, precision, velocidad,
   recursos, riesgo -> presion del NPC que se adapta.

## Parche preparado (parche/, espejo de rutas, no aplicado)

1. `scripts/piloto_movilidad.html`, `piloto_logistica.html`,
   `piloto_agro.html`, `piloto_gaming.html`: paginas
   autocontenidas sin red, canvas con escena de la categoria,
   deslizadores de rasgos, prediccion en vivo, boton «vivir
   20 episodios» que reescribe los pesos y mueve las barras,
   tabla sellada y limites. Nivel online D (navegador).
   Nucleo JS identico al verificado en node.
2. `scripts/build_book_site.py`: copia del parche menu con
   las 4 tarjetas de piloto anadidas a DYNAMIC (hub en vivo).
3. `docs/pilotos_categorias.md`: capitulo del libro.
4. `examples/pilotos_categorias.py`: solo stdlib, `--quick`,
   reproduce las cifras selladas de los 4 pilotos.
5. PDF actualizados en your_files (fuera del parche): pagina
   10 sustituida por piloto + enlace + slogan nuevo; siguen
   siendo 10 diapositivas.

Enlaces que indicara cada PDF (web publica aun antigua
hasta aplicar al cierre 187, declarado en el PDF):
https://fivetechsoft.github.io/weights/libro/piloto-movilidad.html
y analogos logistica/agro/gaming. Ojo: la ruta exacta
depende de donde Pages sirva docs/libro; se declara como
enlace previsto tras aplicar el parche, no como vivo hoy.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, en las 4 categorias:
1. R2 sellado aprendiz >= 0,80 y MAE <= 0,08.
2. Revuelto R2 <= aprendiz - 0,30; constante R2 <= 0,10.
3. Pesos cambian entre lotes (distancia > 0,01) y la
   prediccion queda en [0,1] tras recorte declarado.
4. JS en node: mismo nucleo, R2 sellado identico al Python
   (diferencia < 1e-9) en las 4 categorias.
5. Paginas sin red (0 http externos salvo enlaces), menu
   del parche lista las 4 tarjetas, determinismo 2/2.
6. PDF: 4 ficheros, 10 paginas, texto con enlace del piloto
   y slogan nuevo, sin slogan antiguo; render comprobado.
7. I y bytes declarados: 14 B, I = (R2 - R2_revuelto)/14*1000.
PARCIAL si cruzan 1 y 3 en al menos 3 categorias pero no
todo. NEGATIVO en otro caso. Veredicto honesto (veredicto).
Riesgos: datos simulados declarados, ley lineal construida,
rasgos dados; no es trafico/puerto/invernadero/jugador real;
parche no aplicado hasta cierre 187 (web publica sigue
antigua, vigilancia cada 10 minutos activa).
Siguiente pieza sin encolar: aplicar al cierre 187 junto
al web-libro y avisar a Antonio al verse online.
