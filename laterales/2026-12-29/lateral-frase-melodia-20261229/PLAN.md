# Lateral frase con la inteligencia de la melodia x100 (2026-12-29)

Antonio el 2026-12-29 08:35 CET: crea una frase o frases que
contengan la misma inteligencia que esa melodia (la clasica x100:
9408 frases distintas deducibles en receta de 54 bytes, 174,2
combinaciones/byte, I=1440,9, sellado 100%, revuelto 22,19%).
Definicion operativa heredada: **inteligencia I =
(retenido_ood% - control_revuelto%) / bytes que viajan x 1000**,
en retenido_ood sellado nunca leido, mas alcance deducible por
byte (combinaciones distintas enumeradas / bytes que viajan).

Construccion: misma estructura exacta en texto. 2 motivos
semilla de 8 palabras (grados sobre un lexico ordenado por
altura, intervalos amplios como en la correccion de la melodia),
6 transformaciones (transposicion de lexico, inversion,
retrogradacion, retroinversion, secuencia, rotacion), parametro
-4..4, rotacion de pausas 8, registro de voz -1..1 (baja, media,
alta), 4 cadencias de 4 palabras. Producto 2x6x9x8x3x4 = 10368
combinaciones de frase de 12 palabras; se cuentan las salidas
distintas exactas por enumeracion, no el producto a ciegas.
Plantilla gramatical dada, como la gramatica clasica se dio en
la melodia: «{w0} guarda {w1}; {w2} cruza {w3}, y {w4} vuelve a
{w5} con {w6} hacia {w7}: {c0}, {c1}, {c2}, {c3}.» en voz
declarada. Receta que viaja, codificacion declarada 1 byte por
valor, igual criterio que la melodia: motivos 16 + pausas 8 +
cadencias 16 + contextos 8 + coeficientes de programa 6 = 54
bytes. El lexico y la plantilla se dan, como se dio la escala;
se cuentan los parametros.
Brazos: candidato receta, control_revuelto mismos bytes con
motivos y cadencias permutados, control constante palabra
«casa», tabla memorizada de palabras leidas en el programa de
32 frases. Sellado retenido_ood: 400 combinaciones nunca en el
programa, 4800 preguntas palabra a palabra. Rechazo fuera de
mundo: palabra fuera del lexico se rechaza.
Retorno y correccion: si no cruza, volver al ultimo positivo,
cambiar una cosa con puerta nueva declarada antes en
PLAN-CORRECCION.md; veredicto honesto.

Fuera de la cadena, sin tocar la cadena, ronda 187 intacta,
sin commit ni push, nada encolado, repo weights intacto, sin
tocar roadmap, tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info y
round_status de solo lectura; friccion anotada en INFORME.md
sin modificar el repo. Checkpoint: results.json.
Presupuesto CPU segundos. Presupuesto de bytes a igual coste
dentro de cada brazo: bytes que viajan contados con
codificacion declarada, control revuelto mismos bytes.
Parada declarada: no se ajustan umbrales tras ver resultados;
si no cruza, veredicto honesto negativo o parcial.
metrica_secundaria: dolores por 100 y supervivencia energia
20/+1/-3 sobre retenido final, mas porcentaje de palabras en
lexico; umbral metrica_secundaria reportado: supervivencia
>= 90% y dolores <= 15/100 y lexico >= 95%, sin puerta.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula:
1. Candidato >= 95% retenido_ood sellado.
2. control_revuelto <= 30% y constante <= 30%, mismos bytes.
3. Misma inteligencia que la melodia: combinaciones distintas
   enumeradas >= 9408 y combinaciones/byte >= 174,2, receta
   <= 54 bytes.
4. I >= 1440,9, no peor que la melodia x100.
5. Tabla memorizada bytes >= 4x receta y acierto sellado
   <= 30%.
6. Frase principal exacta entregada, programa de 32 frases,
   rechazo fuera de mundo 100%.
PARCIAL si clausulas 1, 2 y 3 cumplen. NEGATIVO en otro caso.
Veredicto honesto (veredicto). Riesgos: inteligencia definida
por nosotros en mundo con ley; lexico y plantilla dados, no
descubiertos; alcance cuenta frases deducibles de la gramatica,
no todas igualmente bellas ni con sentido pleno; extrapolar a
LLM real hipotesis.
Siguiente pieza sin encolar: descubrir los motivos desde
ejemplos con sonda sellada.
