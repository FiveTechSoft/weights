# Lateral alias parciales / dependientes de contexto (2026-12-26), puerta declarada antes de medir

Orden de Antonio 2026-12-26: «Si, exploralo» a la propuesta de alias
parciales dependientes de contexto, y «Debemos estar cerca». Fuera de la
cadena, sin tocar la cadena ni la ronda 187, sin commit ni push, nada
encolado, repo weights intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con validate_plan
kind='lateral' antes de medir; propuesta de mejora en MCP-PROPUESTA.md si
el uso revela algo. Checkpoint: results.json.

Hereda de lateral-elaboracion-simbolica (POSITIVO 9/9): 48 símbolos,
valor oculto Z12, 4 alias exactos por valor, clase (v(x)+v(y)) mod 12
sin dar la ley, 1200 experiencias con ruido 5% sobre el 75% de parejas,
held-out OOD 576 parejas (25%) nunca vividas, 20 semillas, misma vida
para todos los brazos por semilla y nivel. Tabla 7,7% / 1740 B;
relación 70,1%; símbolo duro aprendido 99,8% mín 98,1%, 0,19
dolores/100, 113 B; estructura dada 99,9% / 112 B; constante y
revuelto 7,7%; pieza apagada = tabla cifra a cifra. Límite declarado
entonces: alias exactos, intercambiabilidad observable sin ambigüedad.

## Pregunta

Cuando los alias dejan de ser exactos —parciales, borrosos, dependientes
de contexto, como en un LLM— ¿el símbolo elaborado viviendo degrada con
gracia o colapsa? ¿Qué elaboración (suave/probabilística, por contexto)
sobrevive, a qué coste en bytes y experiencias, frente a tabla,
relación, símbolo duro y estructura dada?

## Niveles de borrosidad (declarados antes de medir)

Cada símbolo tiene valor primario v(s) en Z12 (4 alias por valor) y
valor secundario v2(s) != v(s) aleatorio por semilla, desconocidos para
el aprendiz. La ley nunca se da.

- L0 exacto (ancla, reproduce la lateral anterior): q=0, siempre v(s).
- L1 parcial q=0,10: en cada encuentro y posición, con prob. q se usa
  v2(s) en vez de v(s); el cambio NO es observable (ambigüedad pura).
- L2 parcial q=0,25: igual, q=0,25.
- L3 parcial q=0,40: igual, q=0,40 (curva exploratoria, sin cláusula
  de puerta; se reporta dónde queda frente al techo).
- C1 contexto observable mitad: encuentro con contexto z en {0,1}
  observable para el aprendiz; la mitad de los símbolos (24, por
  semilla) son polisémicos: usan v2(s) si z=1 y v(s) si z=0; el resto
  siempre v(s). Determinista dado z.
- C2 contexto observable fuerte: los 48 símbolos usan v2(s) si z=1 y
  v(s) si z=0 (remapeo completo según contexto). Determinista dado z.

Vida por nivel: 1200 experiencias sobre parejas de entrenamiento (75%),
z aleatorio en niveles C, ruido de resultado 5% en vida. Held-out OOD:
las 576 parejas nunca vividas. En niveles C se evalúa cada pareja
held-out en ambos contextos (1152 encuentros, evaluación limpia). En
niveles q la clase verdadera es estocástica: se evalúa la accuracy
esperada exacta sobre la distribución verdadera de clase de cada pareja
held-out (sin ruido de evaluación), y dolores/100 = 100*(1-accuracy
esperada). Techo oráculo en niveles q: accuracy esperada de predecir la
clase modal de la distribución verdadera conociendo v, v2 y q (nadie
puede superar ese techo en esperanza). Azar = 1/12 = 8,3%.
Presupuesto: bytes que viajan <= 4096 para todos, contados del artefacto
empaquetado real declarado por brazo. Experiencias: 1200 idénticas para
todos los brazos por semilla y nivel. Comidas/dolores por 100 held-out.

## Brazos de comparación

- A tabla: pareja -> clase por mayoría de lo vivido, ignorando contexto;
  pareja nunca vivida -> mayoría global. Artefacto: entradas únicas
  vividas x 2 bytes (x 6 bits, y 6 bits, clase 4 bits) + cabecera 16.
- B2 relación: analogía anterior sin cambios (fila que coincide >=70%
  en >=3 compañeros y vivió con y; copia su clase), ignorando contexto.
  Bytes = A.
- B3 símbolo duro anterior sin cambios: agrupa por intercambiabilidad
  (filas >=70% en >=3 compañeros, cierre transitivo), tabla
  código x código por mayoría, ignora contexto. Artefacto: código por
  símbolo (bits = ceil(log2(n_códigos)), mínimo 1) + tabla de códigos
  (n_códigos^2 x 4 bits) + cabecera.
- B4 símbolo suave y por contexto (elaboración nueva, declarada):
  códigos probabilísticos aprendidos viviendo por EM sobre la vida.
  Modelo: P(clase|x,y,z) = sum_{a,b} p(a|x,z) p(b|y,z) T[a,b,clase],
  con capacidad K=16 códigos (capacidad de arquitectura declarada, no
  es el número verdadero de valores ni se da la ley, ni los alias, ni
  v2, ni q). En niveles sin contexto p(a|x) no depende de z. EM con
  inicialización por agrupación de filas con umbral 25% (por encima del
  azar 8,3%) más 2 reinicios aleatorios con semilla declarada; se elige
  el de mayor verosimilitud de la vida. Artefacto que viaja y con el que
  se predice (cuantizado, honesto): por símbolo y contexto, top-2
  códigos (id 4 bits + peso 4 bits cada uno, renormalizados al
  predecir); tabla T top-2 clases por pareja de códigos (clase 4 bits +
  peso 4 bits cada una, resto de masa uniforme entre las demás clases).
  Bytes B4 = 16 + n_contextos*48*2 + 16*16*2. Estructura de arquitectura
  dada y declarada: forma factorizada código-pareja (la misma que B3),
  capacidad K=16, y que el contexto observable puede cambiar la
  asignación de código. No se da la ley, ni Z12 como ley, ni alias, ni
  secundarios, ni q, ni qué símbolos son polisémicos. No es trampa en
  el sentido de Antonio porque códigos, pesos y tabla se descubren de
  la experiencia; el sesgo de arquitectura se declara como límite.
- B4-sin-contexto (ablación): idéntico B4 pero p(a|x) ignora z también
  en niveles C; aísla qué aporta el contexto frente a solo lo suave.
  En niveles q coincide con B4 por construcción (no se reporta aparte).
- constante: control constante, clase mayoritaria de la vida.
- revuelto: control revuelto/shuffled, B4 con las clases de la vida
  barajadas entre experiencias (estructura destruida), en L0 y C2.
- pieza apagada: elaboración apagada reproduce A cifra a cifra en cada
  nivel y semilla (misma tabla, mismo artefacto, misma accuracy).
- estructura dada / techo oráculo: en niveles deterministas (L0, C1,
  C2) códigos = valor verdadero en ese contexto, tabla aprendida de la
  misma vida; en niveles q, techo modal con v, v2, q conocidos. Separa
  «elaborar» de «recibir el símbolo» y fija el techo alcanzable.

Ablación declarada: B3 duro vs B4 suave en niveles q (qué aporta lo
suave); B4 vs B4-sin-contexto en C1/C2 (qué aporta el contexto); A/B2
como concreto y relación.

## Puerta (declarada antes de medir, no se mueve)

POSITIVO si todo, en media de 20 semillas:
1. Ancla L0: B4 >= 90% y B3 >= 90% held-out OOD (umbral numérico).
2. L1 q=0,10: B4 >= techo oráculo - 5 puntos.
3. L2 q=0,25: B4 >= techo oráculo - 7 puntos y B4 >= B3 + 20 puntos
   (lo suave sobrevive donde lo duro colapsa).
4. C1 y C2: B4 >= 90% en cada uno; en C2, B4 >= B3 + 20 puntos y
   B4 >= B4-sin-contexto + 15 puntos (el contexto aporta).
5. Bytes que viajan de B4 <= 4096 y <= bytes de A / 2 en todos los
   niveles; métrica secundaria con umbral: dolores de B4 <= 10/100 en
   niveles deterministas (L0, C1, C2) y <= dolores del techo + 7 en
   L1/L2.
6. Controles: constante <= 25% en todos los niveles, revuelto B4
   <= 25% en L0 y C2, pieza apagada = A cifra a cifra en todos los
   niveles y semillas, estructura dada >= 90% en L0/C1/C2.
PARCIAL si B4 degrada con gracia en parte: L0 >= 90%, y (L2 >= techo
- 15 puntos o C2 >= 80%) pero falla alguna cláusula de POSITIVO.
NEGATIVO en otro caso. Veredicto honesto según la puerta literal;
parada declarada: no se ajustan umbrales (70% B2/B3, 25% inicialización
B4, K=16, top-2, niveles q, polisemia C1/C2) tras ver resultados;
incidentes se declaran. Riesgos: EM puede caer en óptimos locales
(reinicios declarados lo mitigan, no lo eliminan); la forma factorizada
código-pareja sigue siendo sesgo de arquitectura que encaja con el
mundo; en lenguaje el contexto no es un bit limpio ni los símbolos
tienen un secundario único; el techo en niveles q baja por ambigüedad
irreducible, no por fallo del aprendiz, y se reporta como tal.

## Límites declarados de antemano

No demuestra lenguaje ni escala. Demuestra, si cruza, hasta qué
borrosidad y dependencia de contexto sobrevive un símbolo elaborado
viviendo, con qué elaboración y a qué coste, y dónde colapsa el símbolo
duro. Siguiente pieza se propone sin encolar nada en la cadena.
