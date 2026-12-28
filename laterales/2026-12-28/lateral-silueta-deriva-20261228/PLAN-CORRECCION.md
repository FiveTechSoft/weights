# Corrección 1: veredicto «desconocida» para fuera de biblioteca

Retorno y corrección desde el PARCIAL de PLAN.md (resultados
en results.json, puerta no movida): cláusulas 1, 3 y 4
ciertas; la 2 falló porque xor no está en la biblioteca de
47 y la métrica le pedía acertar una clase de biblioteca
(0,0% por construcción), mientras su alarma sí cruzó:
95,7% con N=384 salidas sueltas, falsa alarma 1,3%. Producto
cruzó todo: alarma 99,8% con N=96, clase 91,5% con N=48.
Diagnóstico: identificar no es solo elegir del catálogo;
también es poder decir «esto no es ninguna del catálogo»,
igual que en el positivo la forma fuera exigía tabla.

UNA cosa corregida, nada más: tras elegir la mejor silueta
de biblioteca por verosimilitud, bondad de ajuste
chi-cuadrado de los conteos frente a esa silueta esperada;
si estadístico > 24,725 (cuantil 99% chi2 11 gl, mismo
umbral teórico de PLAN.md), veredicto «desconocida / fuera
de biblioteca» en vez de la candidata elegida. Mismo mundo
nivel 4, mismas formas, N, ensayos, semillas, biblioteca,
ruido 5%, bytes y controles que PLAN.md: sin cambio,
uniforme nula, constante, control_revuelto conceptual,
rechazo fuera de mundo 5 prompts, retenido_ood ensayos
independientes sin calibrar umbrales, presupuesto de bytes a
igual coste 1108 B <= 1536 B, supervivencia y dolores
metrica_secundaria derivada con umbral metrica_secundaria:
dolores <= 15/100 y supervivencia >= 90% en el brazo
corregido, sin brazo corregido aquí porque la silueta no
corrige sin pares. Fuera de la cadena, sin_tocar_cadena,
ronda 187 intacta, sin_push, sin commit ni push,
nada_encolado, data/nanowsp_key.npz intacto. MCP real
validate_plan kind='lateral' antes de medir, checkpoint
results-correccion.json, presupuesto CPU segundos.

## Puerta corrección (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula:
1. Invisibles exactos como PLAN.md: TV <= 1e-9 en sin
   cambio, coeficiente, intercambio y umbral; alarma de las
   tres invisibles <= falsa alarma sin cambio + 3 puntos en
   todo N; identificación exacta <= 10% en todo N.
2. Visibles: producto alarma >= 90% en algún N <= 384 con
   falsa alarma <= 5% en ese N y clase >= 90% en algún
   N <= 768; xor alarma >= 90% en algún N <= 384 y
   declarada desconocida >= 90% en algún N <= 768, con
   falsa desconocida <= 5% en producto y sin cambio en ese
   mismo N.
3. Constante: alarma >= 99% con N=96, clase <= 10% y
   declarada desconocida >= 99% con N=96.
4. Uniforme nula alarma <= 5% en todo N; bytes <= 1536;
   rechazo 100%; determinismo exacto salvo cpu_seconds.
PARCIAL si solo producto o solo xor cruza su parte de la
cláusula 2 con cláusula 1 cierta y rechazo 100%.
NEGATIVO en otro caso. Veredicto honesto (veredicto).
Parada declarada (parada): no se ajustan umbral, N, formas
ni semillas tras ver resultados; si no cruza, otra
corrección de una sola cosa o veredicto honesto final.
Riesgos: los de PLAN.md, más que el chi-cuadrado frente a la
mejor candidata elegida con los mismos datos es optimista
(selección), por eso la falsa desconocida se mide en
producto y sin cambio y entra en la puerta. Siguiente pieza
sin encolar según dónde rompa.
