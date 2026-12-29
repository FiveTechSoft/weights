# Lateral TinyLlama extrae (2026-12-29)

Antonio el 2026-12-29 11:14 CET: «extrae toda la inteligencia
de tinyllama». Pregunta: cuanta inteligencia de TinyLlama-1.1B
(base, pesos publicos, solo lectura como oraculo de sondas)
se puede extraer a un artefacto pequeno de estructura,
organizacion y relaciones, sin copiar pesos como destino?
Hipotesis: se extrae donde hay ley (la relacion deduce lo
nunca sondado); donde hay hecho memorizado solo se extrae
copiando tabla, y eso no deduce.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: sondas cortas por
log-verosimilitud de candidatos, sin generacion larga.
Parada declarada: no se ajustan dominios, sondas ni umbrales
tras ver resultados; veredicto honesto. Retorno y
correccion: si una clausula no cruza, volver al ultimo
positivo, cambiar una cosa con puerta nueva declarada antes
en PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Dominios y brazos (declarado antes)

Sonda sellada comun: prompt fijo por dominio, candidatos
declarados, gana el de mayor log-verosimilitud media por
token. retenido_ood: sondas nunca usadas para construir el
artefacto, identicas entre brazos. Dominios:
(D1) ley aritmetica: «a + b =» y «a * b =», a,b en 2..9;
vida = mitad de pares, sellado = otra mitad; artefacto
extraido = regla (operacion) en bytes contados.
(D2) hecho capital: «The capital of X is» candidatos =
capitales del conjunto; vida = 20 paises, sellado = 20
paises nunca sondados al construir; artefacto extraido =
tabla pais->respuesta del modelo en vida (bytes contados),
sin ley que deduzca el sellado.
(D3) hecho simbolo quimico: «The chemical symbol for X is»
candidatos = simbolos; vida 15 elementos, sellado 15.
(D4) gramatica espanola concordancia: «Las ninas ___» verbo
concordado contra no concordado; vida y sellado disjuntos
por sustantivo; artefacto = regla de concordancia.
Brazos: (A) modelo TinyLlama tal cual en sellado;
(B) artefacto extraido solo desde respuestas del modelo en
vida (regla o tabla, bytes contados igual en todos);
(C) control_revuelto: mismas respuestas permutadas entre
sondas de vida, mismos bytes; (D) constante: candidato mas
frecuente en vida. controles todos declarados.
Presupuesto de bytes a igual coste: regla = 8 B declarados;
tabla = 2 B por entrada (indice pais + indice respuesta);
control_revuelto identicos bytes. metrica_secundaria:
I = (retenido_ood% - control_revuelto%)/bytes x 1000 por
dominio y alcance = preguntas deducibles del dominio /
bytes; umbral de metrica secundaria declarado: I y
alcance/byte reportados por dominio, tambien I del modelo
entero (2,2 GB) en la misma escala. Umbral_numerico en
cada clausula de la puerta.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo:
1. ley extraible: en D1 y D4 el artefacto (<= 16 B) acierta
   retenido_ood >= 90% y >= modelo - 10 puntos.
2. hecho no deducible: en D2 y D3 el artefacto tabla acierta
   retenido_ood <= constante + 15 puntos (sin copiar pesos
   no hay deduccion del hecho nunca sondado), aunque en
   vida reproduzca al modelo >= 90%.
3. control_revuelto <= artefacto - 30 puntos en D1/D4;
   constante declarada en todos los dominios.
4. I y alcance/byte declarados por dominio y del modelo
   entero; que se extrae y que no, dicho con cifras.
PARCIAL si cruzan 1 y 3. NEGATIVO en otro caso. Veredicto
honesto (veredicto). Riesgos: TinyLlama base en ingles,
sondas de candidatos no generacion libre; dominios pequenos
declarados; extraer no es destilar ni copiar pesos, el
artefacto no contiene pesos del modelo; la inteligencia
total del modelo (lenguaje abierto) no se mide entera, se
mide lo extraible en estos dominios. Siguiente pieza sin
encolar: sondas de generacion y geometria de embeddings.
