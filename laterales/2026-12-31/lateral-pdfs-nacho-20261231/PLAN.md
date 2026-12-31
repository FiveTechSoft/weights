# Plan lateral — PDF Misión Andalucía y correos a Nacho (2026-12-31)

Antonio: «Regenera los 4 PDF corregidos y prepara los correos a Nacho».

## Objetivo

1. Regenerar los 4 PDF de Misión Andalucía —gaming (Jaén),
   movilidad (Alhaurín de la Torre), logística portuaria
   (Algeciras) y agrotech (El Ejido)— con 10 diapositivas cada
   uno, desde la fuente verificada de pilotos por categoría.
2. Corregir todo lo caduco: nombre «WSPLang» sin guion en todo
   el texto visible, frase vigente «Mejoran cuanto más se usan»,
   eslogan «Tecnología para mejorar la vida de todos» y enlace
   vivo al piloto de cada sector en la web pública
   https://fivetechsoft.github.io/weights/ (piloto-gaming,
   piloto-movilidad, piloto-logistica y piloto-agro, comprobados
   vivos antes de regenerar). Fuera «enlace previsto», «web
   pública aún es la anterior» y cualquier «vista previa privada».
3. Mantener el argumento central sin maquillar: no es IA local
   genérica; es generación dinámica de modelos con WSPLang que
   aprenden de su interacción en tiempo real, reescribiendo
   pesos, sin entrenamiento con hardware costoso. Datos
   simulados declarados; el piloto real se medirá con la misma
   puerta sellada antes de automatizar nada.
4. Dejar preparados los 4 correos exactos a Nacho Martín
   (direccion.smartmobility@misionandalucia.es), uno por
   convocatoria y en el orden gaming, movilidad, logística y
   agro, con destinatario, asunto, cuerpo completo y adjunto
   exacto, listos para el «Envíalo así» de Antonio. Sin enviar
   ninguno en esta pasada.

## Puerta (declarada antes de medir)

1. 4 PDF regenerados, 10 páginas exactas cada uno (40/40),
   render de las 40 páginas sin error y revisión visual de
   portada, tabla comparativa y página 10 de cada sector.
2. Texto extraído de los 4 PDF: «WSP-Lang» con guion = 0
   apariciones; «WSPLang» >= 5 por PDF; «Mejoran cuanto más
   se usan» >= 1 por PDF; «enlace previsto» = 0; «aún es la
   anterior» = 0; «vista previa privada» = 0; URL viva del
   piloto propio >= 1 por PDF y anotación de enlace clicable
   a esa URL en la página 10.
3. Cifras selladas intactas frente a results.json de pilotos:
   R² aprendiz 0,986 / 0,990 / 0,983 / 0,981 y revuelto
   0,538 / −0,666 / −1,333 / −0,115 (movilidad, logística,
   agro, gaming), 120 episodios sellados, 14 bytes, tabla
   comparativa a igual coste y reducción de error frente a la
   media estática 88,2 % / 89,9 % / 85,6 % / 85,4 %.
4. Sector y caso concreto en cada PDF (Jaén, Alhaurín de la
   Torre, Algeciras, El Ejido), «antes del 14 de enero» en
   portada y página 10 «Pruébalo tú» con instrucciones.
5. Correos: 4 borradores exactos en CORREOS-NACHO.md con
   destinatario, asunto, cuerpo y adjunto; orden gaming,
   movilidad, logística, agro; enlace vivo al piloto propio;
   «WSPLang» sin guion; ningún correo enviado.
6. Originales anteriores guardados en pdf-antes/ del scratch;
   los PDF nuevos quedan en ~/workspace/your_files/ con los
   mismos nombres de fichero.

Umbral numérico: páginas = 10 por PDF y 40 en total,
«WSP-Lang» = 0, frases caducas = 0, enlaces vivos clicables
= 4, correos preparados = 4 y enviados = 0.

## Límites honestos previstos

Los pilotos de la web usan datos simulados declarados: el
mecanismo es real y está medido en sellado, pero aún no hay
datos reales de calle, puerto, invernadero ni jugadores; los
PDF y correos lo dicen. La web pública viva aún muestra en su
portada texto antiguo de «vista previa privada» y el nombre
con guion (mejoras de la vista previa pendientes de aplicar al
repo); los enlaces a los pilotos sí están vivos y verificados.
No se afirma WSPLang 1.0 ni financiación del programa.

## Declaraciones MCP

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada encolado a la cadena; la cadena
elige, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json, reanudacion desde results.json y los PDF
generados. Presupuesto CPU segundos: 600 maximo.
Parada declarada: no se ajustan semillas ni umbrales tras
ver resultados; si no cruza, parada y veredicto honesto.
Riesgos declarados antes de medir: la fuente de los PDF puede
no reproducir las cifras si results.json cambió; el render
puede desbordar texto al cambiar frases; la web pública puede
moverse durante la pasada.
Metrica secundaria: reduccion de error frente a la media
estatica por sector, umbral declarado = 85 % minimo en los 4.
Brazos de comparacion declarados a igual coste: aprendiz,
control_revuelto (pesos permutados), constante (paso cero)
y base (pesos cero) para el nucleo de prediccion, repetidos
como no-regresion sin cambiar su veredicto anterior.
Presupuesto de bytes a igual coste: pesos contados en
float32, mismos bytes en todos los brazos.
Controles declarados: revuelta, apagada (constante cero) y
sin memoria (base estatica). Medida en retenido_ood sellado:
episodios sellados nunca vividos, fuera de distribucion de la
vida del aprendiz. Veredicto POSITIVO solo si cruza toda la
puerta; si no, PARCIAL o NEGATIVO honesto.
