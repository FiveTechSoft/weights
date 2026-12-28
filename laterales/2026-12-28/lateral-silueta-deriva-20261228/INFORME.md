# Lateral silueta de la deriva sin etiquetas emparejadas (2026-12-28)

Antonio el 2026-12-28: retorno y corrección hasta positivo.
Último positivo main 78b62f0, etiquetas mínimas: 6 etiquetas
emparejadas corrigen coeficiente, 96 eligen forma conocida,
~600 tabla si forma fuera. Su hallazgo lateral: la silueta
(distribución de salidas solas) ya identificaba la forma en
~1/4 de ensayos al barajar. Esta pieza: ¿detectar e
identificar la deriva solo por la silueta, cero pares
entrada→salida? Mismo peldaño nivel 4: A,B 0..11 uniformes,
heredada A+2B mod 12, ruido 5%, biblioteca de 47 formas,
2000 ensayos por forma y N, N salidas sueltas en
12..1536. Fuera de cadena, ronda 187 intacta, nada encolado,
sin commit/push. Puertas en PLAN.md y PLAN-CORRECCION.md,
cada una validada MCP validate_plan 17/17 antes de medir.
Determinismo exacto al repetir.

Símil fácil: es reconocer a alguien solo por su sombra en la
pared, sin verle la cara. Si la sombra es un rectángulo
perfecto no sabes quién es, mires las veces que mires. Si la
sombra tiene un bulto característico, con unas decenas de
miradas lo reconoces. Y si la sombra no encaja con nadie del
álbum, puedes decir «es un desconocido» aunque no sepas
quién es.

## La biblioteca tiene solo 6 sombras

Las 47 formas producen solo 6 siluetas distintas: una clase
uniforme con 36 formas (todas A+cB, cA+B, umbrales y
A+2B+6AB) y 5 pares de producto A+2B+eAB (e y e+6 comparten
sombra). Predicción declarada antes y confirmada exacta: si
la forma es A+g(B) o g(A)+B con A,B uniformes, la salida es
exactamente uniforme (TV = 0,0000 medido). Coeficiente,
intercambio y umbral son invisibles por silueta a cualquier
N: la respuesta honesta es «no se puede, hacen falta
etiquetas emparejadas» (las 6/96 del positivo).

## Cifras (alarma chi-cuadrado, falsa alarma sin cambio 0,8-1,5%)

- Invisibles (coeficiente A+3B, intercambio 2A+B, umbral):
  alarma 0,6-1,3% en todo N hasta 1536, igual que sin cambio;
  identificación exacta 0,0% siempre (empate de silueta,
  se elige la heredada). Ni 1536 salidas sueltas detectan lo
  que 6 etiquetas emparejadas corrigen.
- Producto A+2B+AB (sombra con bulto: clase 10 sale 26,8%
  frente a 8,3% uniforme, TV 0,290): clase identificada
  91,5% con solo 48 salidas sueltas; alarma 86,3% con 48 y
  99,8% con 96. Identificar cuesta menos que alarmar aquí.
- Xor fuera de biblioteca (TV 0,125): alarma 59,2% con 192,
  95,7% con 384 salidas; declarada «desconocida» 95,7% con
  384 (corrección 1), con falsa desconocida 1,3% en producto
  y sin cambio a ese N. Detecta que hay alguien nuevo, no
  quién: para corregirla siguen haciendo falta pares/tabla.
- Constante: alarma y desconocida 100,0% ya con N=12, clase
  0,0%: la sombra más rara se detecta al instante y no se
  identifica con el álbum.
- Controles: uniforme nula alarma 0,7-1,3% en todo N;
  rechazo fuera de mundo 5/5; 1108 B que viajan
  (544 tabla + 564 siluetas cuantizadas).

## Coste comparado

Etiquetas emparejadas (positivo anterior) frente a salidas
sueltas (esto): coeficiente 6 emparejadas frente a imposible
por silueta; forma producto 96 emparejadas frente a 48
sueltas para identificar su clase (pero la silueta no
corrige la tabla: saber la clase no da los pares); forma
fuera xor ~600 emparejadas para tabla frente a 384 sueltas
solo para alarmar y decir desconocida. La silueta es una
alarma barata y sin supervisión para derivas que deforman
la sombra; no sustituye a las etiquetas para corregir ni ve
las derivas que conservan la sombra.

## Veredictos, sin mover puertas

- Principal: **PARCIAL**. Cláusulas 1, 3 y 4 ciertas; la 2
  falló porque a xor, fuera de biblioteca, se le pedía
  acertar una clase de biblioteca (0,0% por construcción),
  aunque su alarma cruzó con 384.
- Corrección 1 (una sola cosa: veredicto «desconocida» por
  bondad de ajuste frente a la mejor silueta, puerta nueva
  declarada antes): **POSITIVO 4/4** con las cifras de
  arriba.

## MCP usado y fricción anotada

validate_plan 17/17 en ambos planes antes de medir, más
server_info/round_status solo lectura (ronda 187 intacta).
Fricción: el validador exige fraseo exacto («Presupuesto de
bytes a igual coste», «umbral metrica_secundaria: ...»); el
mismo contenido con fraseo equivalente da 15/17. Reproducido
en test_mcp_friccion.py con propuesta de mejora pequeña
(aceptar sinónimos en esos dos checks), sin tocar el repo.

## Límites sin maquillar

A,B uniformes e independientes aproxima la distribución
real de clases nivel 3: si A o B dejan de ser uniformes,
formas hoy invisibles podrían dejar sombra y viceversa, no
medido aquí. La biblioteca contiene producto por
construcción. La silueta alarma e identifica clase, no
corrige: tras la alarma hacen falta etiquetas emparejadas
para arreglar la tabla. Cinco peldaños no son lenguaje;
supervivencia derivada, no medida aquí.

## Siguiente pieza sin encolar

Alarma por silueta en la semilla larga con A,B no uniformes
(¿qué derivas dejan sombra cuando la entrada ya viene
sesgada?); o silueta conjunta de dos peldaños (pares de
salidas consecutivas sin emparejar a entradas) para ver
formas hoy invisibles; o biblioteca que crece sola cuando
la desconocida se repite. Lo elige la cadena, nada encolado.
