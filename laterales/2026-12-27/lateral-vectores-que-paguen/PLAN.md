# Lateral vectores que paguen en el artefacto único nanoWSP (2026-12-27)

Orden de Antonio 2026-12-27 11:58 CET: «Usa agentes y exploralo», tras
preguntar cómo conseguir escribir vectores de un LLM. Fuera de la
cadena, ronda 187 intacta, sin commit ni push (sin_push), nada
encolado, repo weights intacto, sin tocar
tests/test_wsplang_model_fails.py ni workflows. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio validate_plan
kind='lateral' antes de medir; propuesta en MCP-PROPUESTA.md si el
uso revela algo. Checkpoint: results.json y artefacto nanowsp2.bin
en este scratch. data/nanowsp_key.npz intacto y sin versionar. No se
ejecuta código de terceros, sin backprop.

Antecedente medido (lateral-nanowsp-vectores-simbolos, PARCIAL):
artefacto único 3765 B, completo 4,498 bpb texto retenido, puerta
≤4,20 no cruzada; vectores dim 4 SVD-PMI con el MISMO embedding para
contexto y candidato, solo_vectores 4,838, peso 0,0 en la mezcla
elegida en validación, ablación sin_vectores idéntica: no pagaban.
Símbolos solos 4,739, copia sola 4,760, constante/unigrama 4,927,
revuelto 5,124, aleatorio 5,418. Referencias citadas: backprop MLP
3,67 bpb, copia3 3,335 con índice efímero que no viaja.

## Pregunta

¿Pagan los vectores si se escriben bien: dimensión mayor (dim 8) y
factores separados contexto/candidato (A=U·√S, B=V·√S de la SVD de
co-ocurrencia PMI byte→siguiente, rango bajo sin backprop), dentro
del mismo presupuesto que viaja ≤4096 B y la misma puerta de texto
retenido? Primario: bits/byte (bpb) retenido. Secundario: cuánto
paga el vector (ablación sin_vectores y peso en mezcla).

## Mundo y protocolo (idéntico al antecedente)

Texto WSP-LANG.md del repo, 80/20: entrenamiento primer 80%,
held-out retenido OOD último 20%, nunca usado para construir ni
ajustar. bpb sobre cada byte retenido desde su contexto previo
(contexto puede cruzar el corte solo como contexto, igual para todos
los brazos). Semilla 0, una corrida declarada. Validación interna:
último 10% del entrenamiento, solo para elegir de familias
declaradas: pesos de mezcla simplex paso 0,1, escala vectorial en
{0,25; 0,5; 1; 2; 4} y perfil de contexto en {(1,0,0,0),
(0,7;0,3;0;0), (0,6;0,25;0,1;0,05), (0,5;0,25;0,15;0,10)} de más
reciente a más antiguo. Después se reconstruye con el 100% del
entrenamiento e hiperparámetros fijos. Nada ajustado sobre retenido.

## Artefacto único (forma dada vs contenido descubierto)

Un solo fichero nanowsp2.bin; bytes que viajan contados del fichero
real; evaluación recargando el artefacto cuantizado int8, no desde
arrays en memoria. Materializado aparte ≤65536 B.

Forma dada declarada: mezcla de cuatro componentes (copia, símbolos,
vectores, unigrama) con desconfianza graduada (pesos simplex paso
0,1 en validación; copia solo habla si su contexto exacto de 6 bytes
está en el artefacto, confianza fija 0,85 mezclada con unigrama);
dimensión vectorial 8 declarada (mayor que el dim 4 que no pagó);
K=16 símbolos declarado; copia top-40 contextos (reducida desde
top-96 para financiar los vectores dentro de presupuesto: reasignación
declarada antes de medir); almacenamiento solo del vocabulario
presente en entrenamiento (lista de bytes que viaja en el artefacto;
byte no visto: vector cero y masa unigrama suavizada); emisión
byte|símbolo derivada del unigrama dentro del símbolo, no almacenada.

Contenido descubierto del entrenamiento, sin trampas ni ley dada:
(a) vectores: SVD de PMI byte→siguiente, factores separados
A=U·√S (contexto) y B=V·√S (candidato), dim 8, cuantizados int8 con
escala por factor; predicción bilineal contexto ponderado · B más
log-unigrama, escala de familia declarada. (b) símbolos: códigos por
intercambiabilidad, k-means determinista K=16 sobre A+B de bytes
presentes, escalera símbolo→símbolo y pareja→símbolo top-2.
(c) forma compilada: la mezcla anterior. (d) copia top-40 que viaja.

Presupuesto que viaja ≤4096 B contados del fichero.

## Brazos (igual presupuesto ≤4096 B)

completo candidato; solo_vectores, solo_simbolos, solo_copia,
constante/unigrama desde el mismo artefacto recargado; ablaciones
sin_vectores, sin_simbolos, sin_copia (pesos renormalizados sin
re-ajustar en retenido), sin_forma uniforme; control revuelto/
shuffled: artefacto construido desde entrenamiento con bytes
barajados semilla 0, misma forma y presupuesto; pesos_aleatorios:
factores y tablas aleatorios misma forma y dispersión. Referencias
citadas no re-medidas: antecedente completo 4,498, backprop 3,67,
copia3 3,335 índice efímero.

## Puerta (umbral numérico, misma que el antecedente, no se mueve)

POSITIVO si todo, sobre texto retenido:
1. completo bpb <= 4,20.
2. completo supera al mejor componente solo en >= 0,03 bpb y al
   constante/unigrama en >= 0,50 bpb.
3. Bytes que viajan <= 4096 del fichero; métrica secundaria con
   umbral: materializado declarado y <= 65536 B.
4. Ablaciones: sin_vectores y sin_simbolos empeoran >= 0,01 bpb;
   sin_copia empeora >= 0,005 bpb (cada pieza paga, el vector
   incluido: es la cláusula que falló en el antecedente).
5. Controles: revuelto >= completo + 0,50 bpb; pesos_aleatorios
   >= completo + 0,50 bpb; constante dentro de 0,05 bpb del ancla
   4,927 medida en el antecedente con este mismo protocolo.
PARCIAL si completo <= 4,60 bpb y supera al constante en >= 0,25
pero falla alguna cláusula de POSITIVO. NEGATIVO en otro caso.
Veredicto honesto según puerta literal; incidentes se declaran; no
se mueven umbrales, dimensión ni familias tras ver resultados.

Riesgos: dim 8 con factores separados duplica bytes vectoriales y
la copia baja a top-40, puede cobrar más de lo que el vector paga;
rango 8 puede seguir pobre para bigrama; un solo texto mismo dominio.
Parada: CPU pequeña, minutos.

## Límites declarados

Aunque cruce, no es un LLM ni escribir vectores de un LLM de verdad:
es un modelo de bytes en miniatura sin backprop, 4 KB, sin lenguaje
general, escala ni herencia en la semilla. Siguiente pieza se
propone con puerta, nada encolado en la cadena.
