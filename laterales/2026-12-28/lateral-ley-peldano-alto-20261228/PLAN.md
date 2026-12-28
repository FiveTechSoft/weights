# Lateral ley en peldaño alto sin sonda (2026-12-28)

Antonio el 2026-12-28 11:24 CET pregunta siguiente, estrategia
retorno y corrección hasta positivo. Último positivo: niveles
4-5 sin sonda 100% OOD, 544 B, main 7216115. Siguiente opción
declarada no probada: **deriva de ley en peldaño alto sin sonda
propia**. El padre elabora niveles 1-5 con composición
A + 2B mod 12. El heredero deriva nombres 32 y offset
delta=[0,3,3,6], recibe solo sondas escasas niveles 1-3 y
adapta nombres<->offset iterando con rollback como en el
positivo; pero la ley del heredero cambia en el peldaño alto:
brazo principal coeficiente nivel 4 pasa 2->3 (nivel 5 sigue
2); brazo secundario metrica_secundaria coeficiente nivel 5
pasa 2->3 (nivel 4 sigue 2). Sin experiencias nivel 4/5 para
el candidato principal: ¿puede detectar/re-elaborar solo el
peldaño afectado desde abajo, o es información que no está?

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit ni push, nada_encolado, repo weights
intacto, sin tocar roadmap, MCP del repo,
tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo usado por
stdio con validate_plan kind='lateral' antes de medir, más
server_info y round_status de solo lectura. Checkpoint:
results.json. Presupuesto CPU segundos: 2 brazos x 10 semillas
y repetición determinismo del principal.

## Mundo, vida y brazos

Mismo mundo del positivo: 96 símbolos, 12 valores, 4 contextos,
ruido 5%, vida padre 4800/nivel niveles 1-5, presupuesto de
bytes a igual coste: 544 B que viajan hasta nivel 5. Heredero: sonda nivel 1 2400 (1800/600),
nivel 2 900 (600/300), nivel 3 900 (600/300); sonda nivel 4/5
cero para candidato/nada. retenido_ood niveles 2-5: 2000
prompts nunca vividos por semilla y nivel bajo ley nueva del
heredero; nivel 1 parejas nunca vividas x contextos. Azar 8,3%.
Semillas 0..9, medias. Interrogatorio semilla 7.

Brazos comparadores y controles, misma vida salvo declarado:
- candidato/nada: método positivo intacto, tablas 4/5
  congeladas, cero sonda alta. Es a la vez candidato y control
  nada: sin señal alta no hay detección posible que inventar.
- todo_con_sonda4: re-elaborar todo desde vida escasa más sonda
  nivel 4 de 900 (600 asignar) que el candidato no tiene;
  en secundario se le da sonda nivel 5 análoga para tabla 5.
  Mide cuánto compra una sonda alta completa.
- barajado control_revuelto: candidato con offsets rotados un
  contexto.
- constante: clase de reserva nivel 4/5.
- corrección declarada de antemano, solo si el candidato sale
  NEGATIVO (retorno y corrección): retorno al último positivo
  y corrección mínima con señal alta escasa —no sonda de
  elaboración—: 48 etiquetas nivel afectado para elegir entre
  los 12 coeficientes posibles c en A + cB (familia de forma ya
  dada en todo el linaje), 48 etiquetas de validación para
  aceptar solo si mejora a la tabla heredada (rollback si no);
  total 96 etiquetas, re-escribir solo la tabla del peldaño
  afectado, resto congelado. En secundario, etiquetas nivel 5
  y solo tabla 5. Se mide igual en retenido_ood.
Rechazo fuera de mundo 100% exigido. Supervivencia y dolores
metrica_secundaria derivada como antes.

## Puertas (declaradas antes, no se mueven)

Puerta principal sin sonda, POSITIVO si todo, umbral_numerico
en cada cláusula, medias 10 semillas:
1. Candidato nivel 4 >= 85% sin sonda nivel 4, nivel 3 >= 85%,
   nivel 1 >= 90%.
2. Dolores <= 15/100 nivel 4 y supervivencia >= 90%.
3. Barajado <= 25% nivel 4; candidato >= todo_con_sonda4 - 5
   puntos nivel 4 pese a no tener sonda.
4. Bytes <= 1536; constante <= 25%; rechazo 100%.
PARCIAL si nivel 4 >= 70% con rechazo 100% y barajado <= 25%.
NEGATIVO en otro caso. Veredicto honesto (veredicto).

Puerta de la corrección, solo si principal NEGATIVO, POSITIVO
de corrección si todo: nivel afectado >= 85% retenido_ood;
>= nada + 20 puntos; coeficiente elegido exacto en >= 90% de
semillas; etiquetas totales <= 96 frente a 600 de todo;
solo un peldaño re-escrito; barajado <= 25%; bytes <= 1536;
rechazo 100%. Si tampoco cruza, NEGATIVO doble y siguiente
corrección sin encolar. Parada declarada (parada): no se
ajustan semillas, vidas, sondas, deriva, coeficientes,
etiquetas 48+48, umbrales ni rondas tras ver resultados;
principal se repite para determinismo salvo cpu_seconds.
Riesgos: sin etiquetas altas la deriva es en principio
indetectable (clases uniformes), forma factorizada y familia
de coeficientes dadas, tablas densas 12 clases, alias exactos,
cinco peldaños no son lenguaje, supervivencia derivada,
óptimo local nombres/offset ~1/10 sin ancla. Siguiente pieza
sin encolar según dónde rompa.
