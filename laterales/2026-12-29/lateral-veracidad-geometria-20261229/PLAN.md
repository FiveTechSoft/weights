# Lateral veracidad y geometría: ¿correlación compleja o predicción sellada? (2026-12-29)

Antonio el 2026-12-29 07:44 CET: «haz pruebas, muchas.
Comprobemos empíricamente lo que dices». Lo dicho: la veracidad
no es encontrar correlación en una estructura geométrica
compleja (eso puede ser pareidolia); veracidad operativa =
estructura que **predice lo no visto (sellado)** y **sobrevive
al control barajado**. Se comprueba con muchas pruebas, no con
una: 20 semillas × mundos con ley simple, ley compleja, sin ley
(tabla aleatoria), correlación espuria por sesgo de muestreo,
búsqueda entre 500 estructuras aleatorias (comparaciones
múltiples), dibujo geométrico con y sin ley, y ajuste elaborado
(Fourier/polinomio) sobre ruido. Cada pretendiente se juzga con
dos criterios declarados: criterio A (correlación/complejidad:
acierto en vida ≥ 90% o correlación en vida ≥ 0,90) y criterio
B (veracidad: acierto sellado retenido_ood ≥ 90% y caída al
barajar ≥ 50 puntos). Métrica clave: **falsa veracidad** =
fracción de declarados verdaderos por cada criterio que en
sellado quedan ≤ 25% (azar 8,33% en clases, o error grande en
dibujo). Controles: control_revuelto (códigos permutados),
constante, tabla memorizada, estructura aleatoria.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit ni push, nada_encolado, repo weights
intacto, sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con validate_plan
kind='lateral' antes de medir, más server_info y round_status de
solo lectura; fricción que el uso revele se anota en INFORME.md
sin modificar el repo. Checkpoint: results.json. Presupuesto CPU
segundos a minutos. Retorno y corrección: si negativo, volver al
último positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md, repetir sin mover esta puerta.
metrica_secundaria: bytes que viajan por pretendiente y acierto
en vida, reportados sin puerta; umbral metrica_secundaria no
aplica a la puerta.

## Mundos y brazos declarados

Base común: 48 símbolos (12 valores × 4 alias, nombres
barajados por semilla), 4 contextos z=0..3, 12 clases, azar
8,33%, vida 2400 experiencias con ruido 2%, parejas selladas
25% apartadas antes de vivir (retenido_ood), bytes que viajan
contados con codificación declarada, presupuesto de bytes a
igual coste de vida en todos los brazos. Códigos descubiertos por
descenso por coordenadas, 3 reinicios, sin saber la respuesta.

1. **Ley simple verdadera**: clase = (v[x] + (1+z)·v[y]) mod 12.
   Pretendiente símbolo descubierto (32 B) y su control_revuelto.
2. **Ley compleja verdadera**: clase = (v[x] + (1+z)·v[y] +
   v[x]·v[y]) mod 12. Pretendiente con forma compleja correcta
   (códigos ajustados con término producto) y pretendiente con
   forma simple equivocada sobre la misma vida.
3. **Sin ley (pareidolia)**: clase = tabla aleatoria por
   (x,y,z). Pretendientes: símbolo elaborado ajustado igual que
   en 1 (168 B declarados) y tabla memorizada (4608 B), que en
   vida acierta ~100% por construcción.
4. **Correlación espuria**: vida muestreada con sesgo (se acepta
   la experiencia con probabilidad alta solo si una marca
   superficial del nombre de x coincide con la clase), sellado
   sin sesgo. Pretendiente marca superficial; y símbolo verdadero
   ajustado sobre la misma vida sesgada.
5. **Comparaciones múltiples**: mundo sin ley; 500 estructuras
   geométricas aleatorias (códigos al azar) puntuadas en vida;
   se elige la mejor en vida y se mide en sellado. Repetido por
   semilla: 20 elecciones. También 500 sobre mundo con ley como
   contraste (la mejor aleatoria no debería acercarse a la
   descubierta).
6. **Dibujo**: roseta con ley (receta 8 B) contra 36 puntos
   aleatorios sin ley con receta elaborada ajustada por rejilla a
   la mitad; error en la mitad sellada en mm, 20 semillas de
   puntos aleatorios.
7. **Ajuste elaborado sobre ruido (numérico)**: y = ruido puro,
   x uniforme; polinomio grado 15 y Fourier 15 armónicos
   ajustados a 40 puntos de vida; correlación en vida contra
   error sellado en 2000 puntos nuevos. Contraste: y = sin(2πx)
   con el mismo ajuste. 20 semillas.
8. **Elaborada verdadera redundante**: ley simple con bytes
   extra (168 B) misma predicción: veracidad igual, bytes peor.
Rechazo fuera de mundo: símbolo o contexto fuera de vocabulario
se rechaza, cero alucinación exigido.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula, medias de
20 semillas salvo donde se diga:
1. Ley simple: sellado símbolo ≥ 90%; control_revuelto ≤ 25%;
   constante ≤ 25%; rechazo 100%.
2. Ley compleja: forma compleja sellado ≥ 85%; forma simple
   equivocada sellado ≤ 40% (la complejidad solo paga si es la
   ley).
3. Sin ley: símbolo elaborado sellado ≤ 25% y tabla sellado
   ≤ 25%, pese a tabla en vida ≥ 90% (correlación perfecta en
   vida, veracidad nula).
4. Espuria: marca en vida ≥ 70% y sellado ≤ 35%; símbolo
   verdadero sobre vida sesgada sellado ≥ 80%.
5. Múltiples: mejor de 500 aleatorias en vida sin ley sellado
   ≤ 25% en media y en ≥ 18/20 semillas; en mundo con ley, la
   mejor aleatoria en vida queda ≥ 30 puntos por debajo del
   símbolo descubierto en sellado.
6. Dibujo: con ley error ≤ 1 mm; sin ley error medio sellado
   ≥ 15 mm en media de 20 semillas.
7. Ruido numérico: correlación en vida del ajuste Fourier elaborado
   sobre ruido ≥ 0,80 en media y R² sellado ≤ 0,10; sobre
   sin(2πx) R² sellado ≥ 0,90.
8. Falsa veracidad: criterio A declara verdadero al menos un
   pretendiente falso por semilla en media (tabla sin ley y/o
   marca espuria y/o ajuste ruido) y su falsa veracidad ≥ 50%;
   criterio B falsa veracidad = 0% y declara verdadero el
   símbolo de ley simple en ≥ 18/20 semillas.
PARCIAL si cláusulas 1, 3, 6 y 8 cumplen. NEGATIVO en otro
caso. Parada declarada (parada): no se ajustan semillas, vida,
ruido, bytes ni umbrales tras ver resultados; determinismo
repetido cifras idénticas salvo cpu_seconds. Veredicto honesto
(veredicto). Riesgos: mundos con ley discreta construida por
nosotros; veracidad operativa definida para predicción, no
verdad filosófica ni científica general; forma compleja dentro
de familia conocida; extrapolar a LLM real es hipótesis.
Siguiente pieza sin encolar: aplicar criterio B como puerta en
artefacto real con sonda de conducta sellada.
