# Lateral consecuencia anti-colapso (Roll-JEPA en miniatura, 2026-12-27), puerta declarada antes de medir

Orden de Antonio 2026-12-27: «Usa agentes y pruebAlo todo», sobre la
revisión arXiv de hoy (Roll-JEPA, arXiv:2612.37438: predicción latente
+ supervisión de acción/consecuencia contrarresta el colapso sin red
objetivo ni regularizador anti-colapso explícito; cifras de los
autores, preprint sin replicar). Fuera de la cadena, sin tocar la
cadena ni la ronda 187, sin commit ni push, nada encolado, repo
weights intacto, sin tocar tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con validate_plan
kind='lateral' antes de medir; propuesta de mejora en
MCP-PROPUESTA.md si el uso revela algo. Checkpoint: results.json.

## Pregunta

En nuestra elaboración en miniatura, ¿basta la pérdida de consecuencia
(predecir la clase/desenlace tras el encuentro) para que los códigos
no colapsen, sin regularizador de diversidad? ¿O hace falta el
regularizador explícito, como en JEPA clásico? Y sin ninguno de los
dos (solo predicción latente), ¿colapsa?

## Mundo (heredado de elaboración simbólica, POSITIVO 9/9)

48 símbolos superficiales; valor oculto en Z12, 4 alias por valor,
asignación aleatoria por semilla desconocida para el aprendiz.
Encuentro pareja (x, y) -> clase (v(x)+v(y)) mod 12; la ley no se da.
Parejas 2304; retenido OOD (held-out): 576 parejas (25%) nunca
vividas; vida: 1200 experiencias solo de las restantes, ruido de
resultado 5% en vida, evaluación retenida limpia. 20 semillas, misma
vida e inicialización para todos los brazos por semilla. Azar 8,3%.
Comidas/dolores por 100 encuentros retenidos (acierto=comida).
Presupuesto: bytes que viajan <= 4096, contados del artefacto
empaquetado declarado abajo, iguales entre brazos neuronales.
Experiencias idénticas (1200) para todos; CPU solo referencia.

## Elaboración y brazos de comparación

Codificador: tabla de embeddings E (48 x 16), inicialización
N(0, 0,5) por semilla, idéntica entre brazos. Entrenamiento Adam
lr 0,01, 500 épocas batch completo sobre la vida, sin weight decay,
hiperparámetros declarados antes de medir y no ajustados tras ver
resultados. Forma dada declarada: dimensión 16 y arquitectura; no se
da la ley, ni Z12 como estructura (solo hay 12 clases de desenlace
observables), ni los alias, ni el número de valores.

- consecuencia (sin regularizador): cabeza MLP concat(E[x],E[y])
  32->32 GELU ->12, pérdida cross-entropy de la clase vivida. Sin
  regularizador de diversidad ni anti-colapso explícito.
- consecuencia+regularizador: misma pérdida + regularizador tipo
  VICReg sobre E (bisagra de varianza objetivo std 1 por dimensión,
  peso 1,0; covarianza fuera de diagonal, peso 0,1).
- latente_sin_ninguno: solo predicción latente estilo JEPA sin
  consecuencia ni regularizador: predictor MLP 16->32->16 de E[x] a
  E[y], MSE, ambos lados entrenables, sin stop-gradient ni red
  objetivo. Es el brazo «sin ninguno».
- regularizador_solo: predicción latente + regularizador VICReg,
  sin consecuencia. Aísla qué compra el regularizador solo.
- Evaluación común de representación: E se cuantiza int8 por tensor
  (y se des-cuantiza) y se congela; sonda lineal concat(E[x],E[y])
  ->12 entrenada sobre la misma vida (Adam lr 0,01, 300 épocas) para
  todos los brazos neuronales por igual. Accuracy retenida OOD de la
  sonda es la métrica principal; la cabeza propia de los brazos de
  consecuencia se reporta como secundaria.
- Artefacto que viaja (bytes): E int8 48x16=768 + sonda int8
  (32x12+12)=396 + cabecera 16 = 1180 bytes, idéntico en los cuatro
  brazos neuronales. Cabeza/predictor de entrenamiento no viajan
  (declarado; la sonda sí, porque es lo que actúa).
- Métricas de colapso sobre E cuantizado: códigos efectivos
  (agrupación voraz en orden de símbolo con coseno >= 0,90, conteo
  de grupos), rango efectivo (exp de la entropía de valores
  singulares normalizados), coseno medio entre pares, std media por
  dimensión. Diagnóstico post-hoc (no puerta, usa valores ocultos
  solo para evaluar): vecino más cercano con el mismo valor.
- constante: control constante, siempre la clase mayoritaria.
- revuelto: control revuelto/shuffled, brazo consecuencia con las
  clases de la vida barajadas entre experiencias; debe caer a azar.
- pieza apagada: elaboración apagada = tabla base (pareja->mayoría,
  nunca vivida->mayoría global), reproduce la tabla cifra a cifra
  en las 20 semillas.
- tabla: base anterior, bytes = cabecera 16 + 2 por pareja vivida.

## Puerta (declarada antes de medir, no se mueve)

POSITIVO si todo, en media de 20 semillas, con umbral numérico:
1. consecuencia sin regularizador: accuracy retenida OOD >= 90%.
2. consecuencia sin regularizador: códigos efectivos >= 10
   (no colapsado; métrica secundaria con umbral).
3. consecuencia supera a latente_sin_ninguno en >= 20 puntos
   porcentuales de accuracy retenida.
4. consecuencia queda a <= 5 puntos de consecuencia+regularizador
   (el regularizador no es necesario aquí).
5. latente_sin_ninguno colapsa: códigos efectivos <= 5.
6. Bytes que viajan <= 4096 e iguales entre brazos neuronales;
   dolores de consecuencia <= 10 por 100.
7. Controles: constante <= 25%, revuelto <= 25%, pieza apagada =
   tabla cifra a cifra en las 20 semillas.
PARCIAL si consecuencia >= 70% y códigos efectivos >= 10 pero falla
alguna cláusula de POSITIVO. NEGATIVO en otro caso. Veredicto honesto
según la puerta literal. Parada declarada: no se ajustan dimensión,
épocas, lr, pesos del regularizador ni umbral de coseno tras ver
resultados; incidentes se declaran en el informe.
Riesgos: la consecuencia aquí es supervisada (clase observada), más
fuerte que la acción de Roll-JEPA en robótica; el mundo tiene alias
exactos y ley simple, el colapso puede no amenazar igual que en
latentes de imagen; la sonda añade consecuencia al evaluar brazos
latentes (declarado, igual para todos); cuantización int8 por tensor
puede dañar E si hay valores extremos.

## Límites declarados de antemano

No replica Roll-JEPA ni LIBERO; prueba solo la idea transferible
(consecuencia como anti-colapso) en nuestro mundo de alias a igual
vida y bytes. Siguiente pieza se propone sin encolar nada en la
cadena.
