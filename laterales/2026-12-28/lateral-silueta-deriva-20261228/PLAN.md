# Lateral silueta de la deriva sin etiquetas emparejadas (2026-12-28)

Antonio el 2026-12-28: estrategia retorno y corrección hasta
que aparezca el positivo, siempre esta estrategia. Último
positivo preservado main 78b62f0: etiquetas mínimas (6
etiquetas emparejadas corrigen coeficiente, 96 eligen forma
conocida de biblioteca de 47, ~600 tabla si forma fuera).
Hallazgo lateral de aquel positivo: al barajar etiquetas, la
silueta marginal (distribución de salidas solas) identificaba
la forma verdadera en ~1/4 de ensayos. Siguiente pieza sin
encolar, esta: ¿se puede DETECTAR e IDENTIFICAR la deriva
solo por la silueta, con CERO pares entrada→salida?

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit ni push, nada_encolado, repo weights
intacto, sin tocar roadmap, MCP del repo,
tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo usado por
stdio con validate_plan kind='lateral' antes de medir, más
server_info y round_status de solo lectura. Checkpoint:
results.json. Presupuesto CPU segundos: marginales exactas
sobre 144 celdas y miles de ensayos multinomiales
vectorizados, con repetición para determinismo.

## Mundo, predicción y método

Mismo peldaño nivel 4 del positivo: A,B clases 0..11
uniformes independientes (base 100,0% medida), salida clase
mod 12, ruido 5% reemplazo uniforme, heredada A + 2B.
Solo se observan N salidas sueltas sin emparejar: ni A ni B.
retenido_ood: ensayos independientes con semillas fijas,
nunca usados para calibrar umbrales (umbral de alarma
teórico chi-cuadrado, no ajustado a los datos); azar de
identificación exacta entre 47 candidatas 2,1%.
Presupuesto de bytes a igual coste: 544 B de la tabla
heredada más siluetas esperadas de la biblioteca cuantizadas
47x12 B = 564 B si viajan (o se recalculan de las
definiciones); total 1108 B <= 1536 B. Supervivencia y
dolores metrica_secundaria derivada del acierto nivel 4 como
antes, con umbral metrica_secundaria: dolores <= 15/100 y
supervivencia >= 90% en el brazo corregido; aquí no hay
brazo corregido porque la silueta no corrige sin pares, solo
alarma e identifica clase, y eso se declara, no se maquilla.

Predicción falsable declarada antes de medir (teoría): si la
forma es A + g(B) o g(A) + B con A,B uniformes, la salida es
EXACTAMENTE uniforme sea g lo que sea. Por tanto coeficiente
A+3B, intercambio 2A+B y umbral A+2B+6[B>=6] serían
invisibles por silueta a cualquier N (distancia TV = 0), y
la respuesta honesta ahí es «no se puede, hacen falta
etiquetas emparejadas». Producto A+2B+AB y xor
A+2B+(A xor B) no tienen esa estructura: silueta no uniforme,
detectables e identificables en principio.

Formas verdaderas: sin cambio (heredada), coeficiente A+3B,
intercambio 2A+B, umbral B>=6, producto A+2B+AB, xor fuera
de biblioteca, constante 0 (control). Biblioteca: las mismas
47 candidatas del positivo (A+cB, cA+B, A+2B+eAB con e!=0,
A+2B+6[B>=t]), primera la heredada, empate prefiere heredada.
Silueta esperada exacta de cada candidata: distribución
sobre las 144 celdas con ruido 5%. Clases de silueta:
candidatas con marginal idéntica son indistinguibles en
principio; se mide identificación de clase y exacta.

(1) Detección: chi-cuadrado de bondad de ajuste de los
conteos de N salidas frente a la silueta heredada (uniforme),
alarma si estadístico > 24,725 (cuantil 99% chi2 con 11 gl,
falsa alarma nominal 1%). N en 12,24,48,96,192,384,768,1536.
2000 ensayos por forma y N, semillas fijas declaradas en el
código. Falsa alarma medida en sin cambio y en control
uniforme nula (salidas uniformes puras, sin ley).
(2) Identificación: máxima verosimilitud multinomial entre
las 47 siluetas esperadas; acierto de clase de silueta y
acierto exacto de candidata, por forma y N.
Controles y comparadores: sin cambio (falsa alarma),
uniforme nula, constante (debe alarmar pero no identificarse:
no está en biblioteca), control_revuelto conceptual: barajar
pares no cambia la silueta, es exactamente la información
que queda; rechazo fuera de mundo 100% exigido en 5 prompts
como en el positivo. Comparación de coste declarada: 6
etiquetas emparejadas (coeficiente) / 96 (forma) del positivo
frente a N salidas sueltas aquí.

## Puertas (declaradas antes, no se mueven)

POSITIVO si todo, umbral_numerico en cada cláusula:
1. Invisibles exactos: TV a uniforme <= 1e-9 para sin cambio,
   coeficiente, intercambio y umbral; alarma en coeficiente,
   intercambio y umbral <= falsa alarma sin cambio + 3 puntos
   en todo N (no se detectan ni con 1536 salidas), e
   identificación exacta de esas tres formas <= 10% en todo N.
2. Visibles: producto y xor con alarma >= 90% en algún
   N <= 384, con falsa alarma sin cambio <= 5% en ese N; e
   identificación de clase de silueta >= 90% en algún
   N <= 768 para ambas. Se reporta el menor N que cruza.
3. Constante: alarma >= 99% con N=96 e identificación de
   clase <= 10% (detecta, no identifica: hace falta tabla o
   pares, honesto).
4. Uniforme nula: alarma <= 5% en todo N; bytes <= 1536;
   rechazo fuera de mundo 100%; determinismo exacto al
   repetir salvo cpu_seconds.
PARCIAL si solo una forma visible cruza la cláusula 2 y las
invisibles se confirman (cláusula 1), con rechazo 100%.
NEGATIVO en otro caso. Veredicto honesto (veredicto).
Parada declarada (parada): no se ajustan N, formas,
biblioteca, ruido, umbrales ni ensayos tras ver resultados;
si PARCIAL/NEGATIVO, retorno y corrección: diagnosticar,
volver al último positivo y corregir UNA cosa por vez con
puerta nueva declarada antes, hasta positivo o 3 correcciones.
Riesgos: A,B uniformes e independientes aproxima la
distribución real de clases nivel 3; si A o B dejan de ser
uniformes, formas hoy invisibles podrían dejar silueta y
viceversa, eso no se mide aquí; biblioteca contiene producto
por construcción y xor no, mide identificar clase conocida
frente a fuera; cinco peldaños no son lenguaje; la silueta
alarma e identifica clase, no corrige la tabla sin pares.
Siguiente pieza sin encolar según dónde rompa.
