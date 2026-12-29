# Extraer la inteligencia de TinyLlama (2026-12-29)

Antonio: «extrae toda la inteligencia de tinyllama».
**POSITIVO tras retorno y corrección, todo con MCP**
(`validate_plan` 17/17 en PLAN, 17/17 en corrección de sonda
y 17/17 en corrección de control, antes de medir; ronda 187
intacta, nada encolado, sin push).

Fácil: de TinyLlama se extrae en bytes lo que es ley; lo que
es hecho memorizado no se deduce, solo se copia. Sondas
selladas sobre TinyLlama-1.1B base (GGUF Q4_K_M declarado,
solo lectura como oráculo; el artefacto no contiene pesos):
el aprendiz solo ve las respuestas del modelo en la vida y
construye regla o tabla; el sellado nunca se sondó al
construir.

| Dominio | Modelo sellado | Artefacto | Bytes | Revuelto | Constante | I |
|---|---:|---:|---:|---:|---:|---:|
| D1 aritmética +/* | 100% | **100%** | 8 | 0% | 4,69% | 12500 |
| D4 concordancia ES | 62,5% | **100%** | 8 | 0% | 0% | 12500 |
| D2 capitales | 90% | 0% | 40 | 0% | 0% | 0 |
| D3 símbolos químicos | 93,33% | 0% | 30 | 0% | 0% | 0 |

Qué se extrae: la ley. Aritmética y concordancia salen en
una regla de 8 B que deduce el 100% de lo nunca sondado,
igualando o superando al modelo (en español el modelo solo
concuerda 62,5% sellado y 75% en vida; la regla extraída
limpia el ruido). En la misma escala, el modelo entero
(1.100.048.384 parámetros, 2,2 GB fp16) tiene
I = 0,000034 en D1 frente a 12500 del artefacto: la
inteligencia concentrada estaba en la relación, no en los
bytes.

Qué no se extrae: el hecho. En capitales y símbolos el
modelo acierta 90-93,33% sellado y 100% en vida, pero la
tabla construida desde la vida deduce 0% de lo nunca
sondado: cada hecho nuevo hay que sondarlo y copiarlo
(2 B por entrada en nuestro conteo, alcance 1 pregunta/B).
Extraer «toda» la inteligencia factual sin copiar pesos es
imposible por esta vía: o se copia la tabla hecho a hecho,
o se destila, o se queda en el modelo.

Correcciones honestas: (1) sonda por primer token del
candidato (la media por token no terminaba en CPU; 204
sondas con colisión de primer token entre candidatos,
declarado); (2) el control revuelto principal de D1 era
defectuoso —barajar respuestas entre pares recuperaba la
regla verdadera entre solo 3 candidatas, 100%— y se
corrigió permutando las operaciones: 0%, misma puerta.

Límite: dominios pequeños declarados, candidatos cerrados no
generación libre, modelo cuantizado Q4_K_M no fp32, y el
lenguaje abierto de TinyLlama no se midió entero: se midió
lo extraible. Siguiente sin encolar: geometría de embeddings
y sondas de generación.

Ficheros: PLAN.md, PLAN-CORRECCION.md, PLAN-CORRECCION2.md,
experiment.py, correccion.py, mcp_validate*.json,
results.json, results-correccion.json. CPU 264,4 s. El GGUF
(669 MB) queda local en models/TinyLlama-1.1B, fuera del
repo y de cualquier push.
