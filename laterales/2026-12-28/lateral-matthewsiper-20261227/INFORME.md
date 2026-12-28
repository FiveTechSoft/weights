# Revisión X @MatthewSiper — 2026-12-27

Enlace ordenado por Antonio: https://x.com/MatthewSiper/status/2136963418255184048?s=20

## Bloqueo declarado

- Lectura directa de X: bloqueada (browser.open denegado por política de dominio; en revisiones previas del mismo día X devolvió 403).
- Espejos/web: búsqueda por ID exacto `2136963418255184048`, por handle y `site:x.com MatthewSiper` sin ningún resultado que reproduzca el post. No se inventa su contenido ni sus enlaces.
- Fecha deducida del snowflake ID: 2026-12-26 23:12 UTC (2026-12-27 00:12 CET).
- Para cerrar la revisión hace falta navegador en vivo o que Antonio pegue texto/captura.

## Autor (contexto verificado, no contenido del post)

Matthew Siper, Game Innovation Lab (NYU), trabaja en búsqueda evolutiva de programas guiada por LLM con Julian Togelius. Trabajo reciente localizado por vías independientes:

- **Continual Abstraction Discovery (CAD)** — arXiv:2608.17947 (18 ago 2026), IEEE CoG 2026 to appear; página del proyecto https://matt-quant-heads-io.github.io/procedural-content-metageneration/ . Evoluciona generadores Python completos (Sokoban, Zelda, Dangerous Dave, Lode Runner) por mutación/cruce con LLM; desde la generación 8 y cada 5, extrae primitivas reutilizables de los programas sobre el percentil 75 de fitness a un módulo helper de la corrida, las valida (compila + smoke test) y refactoriza solo si el comportamiento no cambia en test de semilla fija. Cifras de autores, sin replicar: 160 corridas completas, diseño 2×2 CAD × API experta; CAD sube el fitness medio final en las 8 comparaciones dominio/API; las bibliotecas aprendidas son adoptadas por la mayoría de programas posteriores y redescubren validación, alcanzabilidad y utilidades estructurales (In Bounds 4.693 llamadas, etc.).
- **ELMER** (arXiv:2608.10196): mutación semántica condicionada por fuerza, Qwen3-8B afinado; 252 búsquedas, cifras de autores.
- **The Time Value of Evolution** (arXiv:2608.13297): un hijo débil puede ser ancestro valioso; LVPG, cifras de autores.
- **ProFiT** (GECCO 2026, CC BY 4.0 el paper): búsqueda evolutiva de programas de trading con LLM.
- Licencia de código/pesos de CAD: no verificada en esta revisión (no se localizó repo en los resultados); no copiar sin comprobar.

No consta que el post trate de CAD ni de ninguno de estos; es el contexto del autor, no el contenido.

## Deduplicación

No es Looped WSP, LastKV, Rattle, JEPA/WorldFlow ni daily X ya informados. Sí toca una línea ya medida por nosotros: elaboración concreto→símbolo (99,8%/113 B), escalera nivel 2 (99,8%/185 B) y mundo nuevo POSITIVO 7/7. CAD es la versión en programas de la misma idea: la abstracción no se declara, se extrae de lo que ya funciona, se valida que no cambia el comportamiento y se reutiliza; el vocabulario de primitivas crece durante la vida. Diferencia honesta: ellos usan un LLM grande como mutador/extractor y fitness de juego; nosotros no tenemos ese mutador ni queremos entrenamiento caro, y nuestro símbolo ya se elabora sin LLM en mundos alias. Lo nuevo aprovechable es el mecanismo de extracción+validación+refactor sin cambio de comportamiento, no el LLM.

## Valoración para WSP-Lang / HarbourRust

- WSP-Lang: CAD sugiere dónde puede actuar la elaboración sin cobrar supervivencia (cuello medido: vetar/escribir/graduar/herencia/forma fallaron): no sobre la decisión en vida, sino extrayendo primitivas reutilizables del artefacto que ya sobrevive, validando equivalencia figura a figura y haciendo viajar la primitiva en los bytes heredados. Es pariente de «estado antes que superficie» (WorldFlow) y de compilar la forma.
- HarbourRust: eco del split por cuerpos y de Rattle: extraer helper solo si la salida es byte-exacta antes/después; ya es nuestra puerta, CAD la formaliza como descubrimiento continuo.

## Candidato con puerta (sin encolar; cadena elige, ronda 187 intacta)

Extracción de primitivas en la semilla: periódicamente, de los artefactos/organismos con mejor fitness, extraer la sub-estructura recurrente (celda, regla, código) a primitiva heredable; se acepta solo si el comportamiento en protocolo fijo es idéntico figura a figura (como su refactor validado) y viaja en ≤ bytes declarados. Puerta declarada antes de medir: deriva larga heredero ≥90% supervivencia, dolores ≤10, ≥5 pp sobre base 186 a iguales bytes que viajan, y pieza apagada = base cifra a cifra; negativo si la primitiva extraída no paga sus bytes o la validación de equivalencia rechaza >50% de extracciones. Controles: constante, barajado, extracción aleatoria de igual tamaño.

Sin commit ni push. Cadena y ronda 187 intactas.

## Actualización 2026-12-27 23:51 CET — t.co resuelto: WeightSmith

Antonio pegó https://t.co/OdCUFdAaXz. Resuelto sin inventar: lleva a
https://github.com/matt-quant-heads-io/weightsmith (mismo namespace que la
página de CAD citada arriba, así que encaja con el post de @MatthewSiper;
el texto del post sigue sin leerse por bloqueo X). Repo creado 2026-12-25,
commit 724f1d7, 35 commits, licencia MIT (código; datasets/APIs aparte).

Qué es: laboratorio de weight-space programming donde un LLM inspecciona
tensores, escribe programas que editan pesos concretos, prueba el resultado,
con historial de ediciones reproducible/rebobinable (wsp.lab
init/apply/history/probe/build), ablación de circuitos y comparación contra
entrenamiento ordinario. Cifras de autores, sin replicar aquí:

- Sudoku: red de 5 bloques en bucle resuelve 4.096/4.096 Sudoku-Extreme con
  1.976 pesos no nulos y cero pasos de entrenamiento; humanos escribieron
  3 bloques (candidatos, contradicción, elegir celda) y Kimi K3.1 Pro los 2
  de decisión/rollback. Repetición: 2.048 puzles nuevos resueltos; desactivar
  un peso de rollback baja a 369. Reescribirlo es poco fiable: dos sesiones
  Kimi nuevas, 770/2.048 (37,60%) cada una; tercera sin elegir solver.
- Cinco maestros editando un transformer de 50M (50 ediciones): Opus lidera
  ARC-Easy retenido con crédito compartido en empates (38,00% vs AdamW
  26,19%); con crédito único el liderato se borra (25,53% vs 26,08%) hasta
  continuar con AdamW. Una sesión por maestro: repetibilidad abierta.
- Kimi solo 33,21% ARC-Easy reservado vs AdamW 28,17% (5 ensayos); no
  transfiere a ARC-Challenge/OpenBookQA; entrenar después baja la media.
- Feedback tras 200 ediciones: ventaja en desarrollo +10,92 pp desaparece
  en retenido (-0,42 pp, IC95 -2,62 a +1,72).
- Texto inglés: entrenamiento ordinario gana. enwik8 Muon 1,562 bpb, Muon
  con coach Kimi 1,581, mejor red programada a mano 2,93. Ejemplo bigram
  a mano: 8,0000 -> 4,6110 bpb.
- Circuito de copia protegido sobrevive al preentrenamiento (93,2% vs 26,3%
  libre) pero cuesta +12,2% tokens para igual validación; programa Kimi
  +4,4% tokens.

Deduplicación: no es llm.asm/superalesha (inferencia bare-metal) ni CAD en
sí. Sudoku en bucle con pesos escritos ya lo conocíamos por Looped WSP de
Heakl (reproducido 100% laberintos); lo nuevo aquí es el laboratorio
completo con historial rebobinable, ablación de un peso, comparación
honesta contra AdamW con crédito único/compartido, y el negativo en texto:
escribir pesos paga donde la ley es conocida/compositiva, no en lenguaje
general — misma frontera que medimos hoy (compilar 100% OOD, escribir sin
ley 11,3%, entrenar memoriza en compositivo pero gana en enwik8).

Valoración: nos sirve como espejo y disciplina, no como atajo. Historial de
ediciones reproducible + ablación + crédito único en retenido es exactamente
nuestra puerta aplicada por otro; el feedback que no transfiere a retenido
advierte contra celebrar desarrollo. Para HarbourRust, eco menor: historial
rebobinable de incrementos con equivalencia verificada.

Candidato con puerta, sin encolar: auditoría de edición programada en
miniatura propia — historial de ediciones con rollback exacto byte a byte,
ablación de la pieza clave y puntuación solo en retenido con crédito único;
puerta: retenido >=5 pp sobre AdamW/emparejado a igual presupuesto y
rollback reproduce la salida inicial exacta; negativo si la ventaja vive
solo en desarrollo o en empates. Cadena y ronda 187 intactas, sin push.
