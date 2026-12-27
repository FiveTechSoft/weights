# Lateral escalera nivel 2 con borrosidad y contexto observable (2026-12-27), puerta declarada antes de medir

Orden de Antonio 2026-12-27: «Lanza las tres en paralelo». Pieza 3 de 3:
¿sobrevive el segundo peldaño cuando el primero es borroso pero el
contexto desambigua, y dónde colapsa con ambigüedad invisible? Fuera de
la cadena, sin_tocar_cadena, ronda 187 intacta, sin_push, sin commit ni
push, nada_encolado, repo weights intacto, sin tocar
tests/test_wsplang_model_fails.py ni workflows, data/nanowsp_key.npz
intacto. MCP real del repo (engine/wsplang_mcp_server.py) usado por
stdio con validate_plan kind='lateral' antes de medir; propuesta de
mejora en MCP-PROPUESTA.md si el uso revela algo. Checkpoint:
results.json.

Hereda: escalera nivel 2 POSITIVO 6/6 con alias exactos (99,8%, 185 B);
alias parciales PARCIAL (contexto observable rescata 96,4%/85,6% con
suave base, ambigüedad invisible colapsa); anotar duda PARCIAL
(inferencia fuerte B5: C2 nivel 1 98,9% a 1200, Q10 77,0% techo 81,1%,
Q25 44,8% techo 56,8%). Esta lateral compone esos dos resultados: el
nivel 1 borroso alimenta el nivel 2.

## Pregunta

Con la misma vida y los mismos bytes por nivel, ¿la escalera de dos
niveles elaborados viviendo (nivel 1 suave que anota duda + nivel 2
sobre la distribución de clases elaboradas) sobrevive en contexto
observable (C1/C2), degrada con gracia frente al techo oráculo en
ambigüedad invisible (Q10/Q25/Q40), o el error del primer peldaño se
multiplica y colapsa el segundo?

## Mundo y curva de borrosidad (declarados antes de medir)

48 símbolos, valor primario oculto v en Z12 (4 alias/valor), valor
secundario oculto v2 != v por símbolo, leyes no dadas: nivel 1 pareja
(x,y) -> a = (vx+vy) mod 12; nivel 2 pareja de parejas -> (a+2b) mod 12.
Niveles: L0 q=0 ancla exacta; Q10/Q25/Q40 ambigüedad invisible, cada
símbolo usa v2 con prob. q por posición y encuentro, no observable;
C1 contexto observable z en {0,1} por encuentro completo, mitad de
símbolos polisémicos (v2 si z=1); C2 los 48 polisémicos, remapeo
completo determinista dado z. En niveles C el mismo z rige las dos
parejas componentes del encuentro de nivel 2. Vida idéntica corriente
para todos los brazos por semilla y nivel: fase 1, 1200 experiencias de
parejas del 75% de parejas de entrenamiento, ruido de resultado 5%;
fase 2, 1200 experiencias de parejas de parejas con componentes del
75% de entrenamiento, ruido 5%. Retenido_ood nivel 2: 2000 cuádruplas
nunca vividas en fase 2, componentes de las 2304 parejas (incluidas las
576 nunca vividas en fase 1); en C cada cuádrupla en ambos contextos
(4000 encuentros, evaluación limpia); en Q accuracy esperada exacta
sobre la distribución verdadera de clase final. Techo oráculo en Q:
clase modal de la distribución verdadera conociendo v, v2 y q
(enumeración exacta de los 16 casos de secundarios); en C/L0 estructura
dada con códigos verdaderos por contexto y tablas aprendidas de la
misma vida. 20 semillas, media y mínimo por semilla (optimización no
convexa). Azar 1/12 = 8,3%. Comidas/dolores por 100 retenido_ood.
Bytes que viajan <= 4096, contados del artefacto empaquetado real por
brazo y nivel, declarados abajo. Experiencias: 2400 para todos.

## Brazos de comparación

- A tabla concreta nivel 2 (base): memoriza cuádrupla -> clase por
  mayoría de fase 2 ignorando contexto; nunca vivida -> mayoría global.
  Bytes: cabecera 16 + entradas únicas x (4x6+4 bits).
- C candidato escalera borrosa: nivel 1 = suave fuerte B5 de anotar
  duda sin cambios (EM K=16, 20 reinicios estructurados/espectrales/
  aleatorios, alineación de etiquetas entre contextos, recocido
  beta 0,85->1, selección por verosimilitud de vida, artefacto top-2
  cuantizado 4 bits: 624 B sin contexto, 720 B con contexto); cada
  pareja componente se reduce a distribución sobre clases de nivel 1
  desde el artefacto cuantizado; nivel 2: tabla clase x clase ->
  distribución de clase final estimada de fase 2 con conteos ponderados
  por el producto de distribuciones componentes, suavizado 0,1 por
  clase, artefacto top-2 cuantizado (12x12x2 B = 288 B); predicción
  argmax de la mezcla. Bytes C = bytes nivel 1 + 288. Estructura dada
  declarada: forma factorizada código-pareja, K=16, contexto puede
  cambiar asignación, forma clase-de-pareja x clase-de-pareja en nivel
  2. No se dan leyes, coeficientes, alias, secundarios, q ni polisemia.
- C-sin-contexto (ablación sin contexto): idéntico C pero el nivel 1
  ignora z también en C1/C2 (624 B + 288 B). En L0/Q coincide con C por
  construcción y no se reporta aparte.
- H escalera dura: nivel 1 símbolo duro anterior (agrupar
  intercambiables filas >=70% en >=3 compañeros, cierre transitivo,
  ignora contexto) + tabla clase x clase mayoría de fase 2. Bytes:
  código por símbolo + tabla de códigos + tabla nivel 2 12x12x4 bits +
  cabecera.
- E sin nivel 1 (ablación: quitar nivel 1): reductor concreto pareja
  memorizada de fase 1 (nunca vivida -> mayoría) + tabla clase x clase
  de fase 2. Bytes: entradas fase 1 x (2x6+4 bits) + tabla nivel 2 +
  cabecera.
- constante: control constante, clase mayoritaria de fase 2.
- revuelto: control_revuelto/shuffled, C con clases de ambas fases
  barajadas entre experiencias, en C2 y Q25; debe caer cerca del azar.
- pieza apagada: C con elaboración apagada reproduce A cifra a cifra
  en cada nivel y semilla (misma tabla, mismos bytes, misma accuracy).
- estructura dada / techo oráculo: como arriba; separa elaborar de
  recibir el símbolo y fija el techo alcanzable en cada nivel.

Ablación declarada: C vs C-sin-contexto en C1/C2 (qué aporta el
contexto al segundo peldaño); C vs H (qué aporta anotar duda frente a
símbolo duro al componer); C vs E (qué aporta elaborar nivel 1 frente a
memorizarlo); curva completa L0/Q10/Q25/Q40/C1/C2, no un punto.

## Puerta (declarada antes de medir, no se mueve)

POSITIVO si todo, en media de 20 semillas, umbral_numerico en cada
cláusula:
1. Ancla L0: C >= 90% retenido_ood nivel 2.
2. Contexto observable sobrevive: C1 >= 85% y C2 >= 85%; en C2,
   C >= C-sin-contexto + 15 puntos y C >= H + 20 puntos.
3. Ambigüedad invisible degrada con gracia: Q10 >= techo oráculo
   nivel 2 - 10 puntos y Q25 >= techo - 15 puntos (Q40 curva
   exploratoria sin cláusula, se reporta dónde colapsa).
4. Bytes de C <= 4096 y <= bytes de A / 2 en todos los niveles;
   metrica secundaria con umbral: dolores <= 15/100 para C en niveles
   deterministas (L0, C1, C2) y <= dolores del techo + 15 en Q25.
5. Controles: constante <= 25% en todos los niveles, revuelto C
   <= 25% en C2 y Q25, pieza apagada = A cifra a cifra en todos los
   niveles y semillas, estructura dada >= 90% en L0/C1/C2, y
   C >= E + 20 puntos en L0 (elaborar nivel 1 paga frente a memorizar).
PARCIAL si no POSITIVO pero C degrada con gracia en parte: L0 >= 90% y
(C2 >= 70% o Q10 >= techo - 15 puntos) con controles de la cláusula 5
en verde salvo la comparación con E. NEGATIVO en otro caso. Veredicto
honesto según la puerta literal (veredicto); parada declarada (parada):
no se ajustan niveles q, polisemia, K=16, top-2, suavizado 0,1, vidas
ni umbrales tras ver resultados; incidentes se declaran. Presupuesto
CPU declarado: minutos razonables reutilizando B5 sin cambios; si se
supera se declara y se reporta lo medido sin mover la puerta. Riesgos:
el error de nivel 1 se compone multiplicativamente en nivel 2 (dos
reducciones por encuentro); óptimos locales EM persisten pese a
reinicios; forma factorizada en ambos niveles es sesgo de arquitectura
que encaja con el mundo; contexto como bit limpio y un único
secundario por símbolo, lejos del lenguaje; el techo en Q baja por
ambigüedad irreducible compuesta, no por fallo del aprendiz, y se
reporta como tal; bytes del nivel 2 top-2 pueden truncar la duda que
el nivel 1 anotó.

## Límites declarados de antemano

No demuestra lenguaje ni escala ni tercer peldaño. Demuestra, si
cruza, hasta qué borrosidad sobrevive el segundo peldaño elaborado
viviendo, qué aporta el contexto observable al componer, y dónde
colapsa con ambigüedad invisible frente a su techo. Siguiente pieza se
propone sin encolar nada en la cadena.
