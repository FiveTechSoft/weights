# Lateral extraer la inteligencia de Qwen con nuestro MCP (2026-12-29): principal NEGATIVO, corrección POSITIVO 5/5

Pedida por Antonio («extrae la inteligencia de qwen 4, usa nuestro
mcp»). Fuera de la cadena, ronda 187 intacta, nada encolado, sin
commit ni push. Puertas declaradas antes de medir y validadas con el
MCP real por stdio: `validate_plan kind='lateral'` **17/17** en el
plan principal y **17/17** en la corrección; `model_summary` también
ejercitado antes de medir (`mcp_validate.json`,
`mcp_validate_correccion.json`). Evidencia: `experiment.py`,
`correccion.py`, `results.json`, `results-correccion.json`.
CPU ~10 s + ~8 s.

## Honestidad: no hay Qwen4 en esta máquina

El único Qwen local es **Qwen2.5-0.5B** (24 capas, hidden 896, vocab
151936; `model_summary`: 290 tensores BF16, 494.032.768 parámetros,
embedding 27,6% de los parámetros, fichero 988.097.824 B). El Qwen4
de Antonio vive en su iMac con Windows, inaccesible desde aquí.
Todo lo medido es de Qwen2.5-0.5B; nada se atribuye a Qwen4.
Sin copiar pesos como destino: el artefacto extraído es código
simbólico pequeño, no una copia ni destilación para reutilizar el
modelo.

## Qué se extrajo

6 relaciones escritas a mano sin mirar salidas (capital-de, plural,
pasado, comparativo, antónimo, moneda-de), 20 pares cada una,
12 de vida y 8 sellados sin solape. Vocabulario cerrado de 198
palabras. Extracción: embedding por palabra → PCA dim 8 → código
int8 por palabra; vector de relación = media de (código B − código A)
en los pares de vida. Artefacto viajero: 198×8 + 6×8 = **1632 B**.
Predicción sellada 8 vías (azar 12,5%): candidato más cercano a
código(A)+vector. 48 preguntas selladas, combinaciones nunca vividas.

## Principal NEGATIVO honesto, corrección POSITIVO 5/5

Principal: sellado **66,7%** (32/48), constante 12,5%, pesos
aleatorios 12,5%, pieza apagada exacta, pero revuelto 35,4% > 25%:
cláusula de control rota, NEGATIVO literal. Causa: barajar vectores
entre relaciones filtra el tipo de respuesta —los candidatos son del
tipo B y los vectores morfológicos apuntan parecido—, así que un
vector equivocado aún aterriza en la zona correcta.

Retorno y corrección, una sola cosa, misma puerta declarada antes:
control revuelto correcto, permutar la asignación palabra→código
(mismos bytes, estructura destruida). Resultado: revuelto **12,5%**,
sellado 66,7%, constante 12,5%, aleatorio 12,5%, 1632 B, pieza
apagada exacta: **POSITIVO 5/5**. El revuelto entre relaciones queda
como secundario (35,4%): también es un dato, las relaciones
morfológicas comparten dirección.

## Por relación: qué inteligencia sale y cuál no

| Relación | Sellado |
|---|---:|
| plural | 100% |
| pasado | 87,5% |
| comparativo | 87,5% |
| antónimo | 75,0% |
| capital-de | 37,5% |
| moneda-de | 12,5% (azar) |

Se extrae la **geometría relacional del diccionario**: la morfología
viaja como traslación en el embedding y deduce pares nunca vistos.
No se extrae el **hecho** como traslación: capital flojea y moneda
está en azar; ese conocimiento no vive como un vector sumable en el
embedding, vive repartido en las capas y se lee en contexto, no en
el diccionario suelto.

## Escala común

I = (sellado − revuelto)/bytes×1000 = (66,7 − 12,5)/1632×1000 =
**0,332**. Alcance: 198 palabras × 6 relaciones = 1188 combinaciones,
**0,73 combinaciones/B**. Si viajara el modelo entero para la misma
deducción, I = 5,5×10⁻⁷: el artefacto concentra ~605.000× por byte,
pero en absoluto es pobre frente a nuestros miniatura (I de miles):
paga 8 B por palabra de un vocabulario cerrado y solo deduce al
66,7%. Concentrada gana a su propio modelo; extensa y en absoluto,
la extracción es estrecha. Una palabra nueva no tiene código sin
volver al modelo: el diccionario extraído no se autoextiende.

## Límites

Modelo 0,5B, no Qwen4; vocabulario cerrado de 198 palabras inglesas;
relaciones y pares escritos por nosotros; PCA dim 8 y cuantización
int8 pueden aplastar señal (dim mayor no probada en esta pieza);
candidatos del tipo B dados por la pregunta; moneda-de comparte B
entre pares (candidatos sellados 7, declarado en el código);
11 palabras multitoken (media de subtokens). No mide lenguaje
abierto, razonamiento ni composición: eso no se extrajo.

## MCP

Uso real: `validate_plan` exigió declarar retenido OOD y métrica
secundaria antes de medir (15/17 → 17/17); `model_summary` dio
parámetros, componentes y el peso del embedding sin cargar el modelo.
Lo que el uso reveló: `validate_plan` no exige declarar qué modelo
hay realmente disponible local frente al pedido, ni que el control
revuelto no filtre el tipo de respuesta cuando los candidatos son
del tipo B, ni vocabulario cerrado frente a abierto en laterales de
extracción. Propuesta en `MCP-PROPUESTA.md`, servidor no tocado.

## Siguiente pieza propuesta (sin encolar)

Extraer en contexto: representación de capa media (la 11 fue el pico
de alias el 2026-12-26) con la palabra en frase de relación, a ver si
el hecho (capital, moneda) aparece como traslación ahí donde el
embedding no lo tiene; y códigos que se autoextiendan a palabra nueva
por deletreo/contexto sin volver al modelo. Nada encolado.
