# Lateral las frases construyen la inteligencia (2026-12-29)

Antonio el 2026-12-29 08:13 CET: demostrar que la
inteligencia del LLM se construye de la inteligencia de las
frases y de las relaciones entre las frases, aumento de
organización y estructura. Definición operativa declarada,
la misma de la escalera: **I = (retenido_ood% −
control_revuelto%) / bytes que viajan × 1000**, en preguntas
selladas nunca escritas en el corpus. Retorno y corrección:
si una cláusula no cruza, volver al último positivo, cambiar
una cosa con puerta nueva declarada antes en
PLAN-CORRECCION.md y repetir sin mover esta puerta.

Fuera de la cadena, sin tocar la cadena, ronda 187 intacta,
sin commit ni push, nada encolado, repo weights intacto, sin
tocar roadmap, tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, más server_info
y round_status de solo lectura. Checkpoint: results.json.
Presupuesto CPU segundos: 10 semillas, determinismo repetido.
Presupuesto de bytes a igual coste: hechos guardados por el
nano, 2 bytes por hecho (sujeto, objeto); control_revuelto
con los mismos tokens y los mismos bytes. Parada declarada:
no se ajustan semillas, preguntas, corpus ni umbrales tras
ver resultados; veredicto honesto.

## Demostración declarada

Mismo nano aprendiz en todas las condiciones, empieza vacío
sin saber nada del mundo: extrae de cada frase el par
ordenado (primer token, último token) y la plantilla (tokens
intermedios); la pregunta usa las palabras «progenitor» y
«vive» para elegir plantilla (anclaje de forma declarado).
Los valores y la estructura los aprende solo de las frases;
sin trampas: ninguna pregunta sellada está escrita en el
corpus. Mundo por semilla: 24 personas, árbol de progenitor
único, ciudad por persona entre 4. Corpus estructurado:
«Ana es progenitor de Leo.» por arista (23) y «Ana vive en
Roma.» por persona (24); 47 frases. La identidad compartida
entre frases (Leo hijo en una, progenitor en otra, vecino en
otra) es la relación entre frases.

Condiciones, mismo nano:
- vacio: sin corpus.
- estructurado: corpus tal cual.
- dosis 25% y 50%: subconjunto aleatorio de frases
  (aumento de organización, curva).
- control_revuelto (barajado): mismos tokens exactos del
  corpus permutados entre huecos de sujeto y objeto; mismas
  frases, longitudes y bytes, estructura destruida.
- aisladas: mismo corpus pero la memoria se reinicia tras
  cada frase, solo queda el último hecho; ablación de las
  relaciones entre frases (no acumula).
- constante: primera persona / primera ciudad / no.

Preguntas selladas retenido_ood, 200 por categoría y
semilla, generadas aparte, ninguna escrita en el corpus:
- deducir: ¿quién es el abuelo de X? (dos frases combinadas;
  azar ~4%).
- combinar: ¿en qué ciudad vive el abuelo de X? (tres
  frases; azar 25%).
- ancestro: ¿es A ancestro de B?, mitad sí mitad no
  (cadena de frases; azar 50%).
Categoría aparte, no OOD: directo ¿quién es el progenitor
de X? (está en una frase). Rechazo fuera de mundo: nombre
ausente se rechaza. metrica_secundaria: OOD por dosis de
corpus; umbral de metrica secundaria declarado: se reporta
la curva, con puerta en la cláusula 3.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula, medias
de 10 semillas salvo rechazo:
1. vacio, control_revuelto y aisladas: retenido_ood
   <= 40% cada una (mismos tokens sin estructura, o frases
   sin acumular, no construyen deducción).
2. estructurado: retenido_ood >= 90% y directo >= 90%;
   I_estructurado > 0 con bytes declarados.
3. Curva de organización: OOD 100% > OOD 50% > OOD 25%
   (más frases relacionadas, más inteligencia deducida).
4. constante <= 40%; rechazo 100%.
PARCIAL si cláusulas 1 y 2 cumplen. NEGATIVO en otro caso.
Determinismo repetido cifras idénticas salvo cpu_seconds.
Veredicto honesto (veredicto). Riesgos: inteligencia
definida por nosotros para este mundo con ley; el nano
recibe la forma de extracción y el anclaje de plantilla por
palabra de la pregunta (forma dada), descubre valores y
estructura; no es entrenamiento por gradiente ni un LLM
real: demuestra el mecanismo (frases + identidad compartida
entre frases -> deducción sellada) en miniatura, extrapolar
a LLM real es hipótesis. Siguiente pieza sin encolar: mismo
corpus con aprendiz estadístico sin plantilla dada, si la
cadena elige.
