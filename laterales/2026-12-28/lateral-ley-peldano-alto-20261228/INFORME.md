# Lateral ley en peldaño alto sin sonda (2026-12-28): NEGATIVO sin señal, POSITIVO la corrección mínima

Antonio el 2026-12-28 11:24 CET: siguiente, con estrategia
retorno y corrección hasta positivo. Último positivo: niveles
4-5 sin sonda 100% OOD / 544 B (main 7216115). Siguiente
opción declarada no probada: la ley deriva en el peldaño alto
sin sonda propia. Padre A + 2B mod 12 en niveles 2-5;
heredero deriva nombres 32 + offset [0,3,3,6], sondas solo
niveles 1-3 (2400/900/900), adapta nombres<->offset iterando
con rollback como en el positivo, pero el coeficiente nivel 4
pasa 2->3 (principal; secundario nivel 5 pasa 2->3 con offset
[2,5,1,4]). Candidato/nada: cero experiencias nivel 4/5.
Fuera de cadena, ronda 187 intacta, nada encolado, sin
commit/push. Puerta y corrección declaradas antes en PLAN.md,
validada MCP validate_plan 17/17 (mcp_validate.json;
server_info/round_status solo lectura). 10 semillas/brazo,
retenido OOD 2000 prompts/nivel/semilla bajo ley nueva,
determinismo exacto salvo cpu_seconds (88,6 s).

## Principal (ley nivel 4: 2->3): NEGATIVO, como manda la información

- Candidato/nada: nivel 1 100,0%, nivel 2 100,0%, nivel 3
  100,0% —la base positiva se reproduce entera— y nivel 4
  **8,45%** (azar 8,3%), nivel 5 8,39%, dolores 91,6/100,
  supervivencia 0%, 544 B. La escalera de abajo está perfecta
  y no dice nada del peldaño que cambió: sin etiquetas altas
  la deriva es indetectable, no un fallo de método.
- Todo con sonda nivel 4 (600 asignar que el candidato no
  tiene, re-elaborando todo): nivel 4 60,58%. Una pasada
  8,45%, ciego 8,22%, barajado 8,00%, constante 8,07%.
  Rechazo fuera de mundo 5/5.
- Puerta principal: cláusulas 1-3 falsas, 4 cierta.
  **NEGATIVO** sin mover umbrales.

## Corrección declarada (retorno al positivo + señal mínima): POSITIVO 5/5

Retorno al último positivo y corrección mínima: 48 etiquetas
nivel 4 para elegir coeficiente entre los 12 de la familia
A + cB ya dada, 48 de validación para aceptar solo si mejora
la tabla heredada (rollback si no), re-escribir solo la tabla
nivel 4, resto congelado. Total 96 etiquetas frente a las 600
de todo.

- Corrección: nivel 4 **100,0% OOD** (mín. semilla 100,0%),
  nivel 5 100,0%, supervivencia 100%, 544 B. Coeficiente
  elegido exacto (c=3) en 10/10 semillas, aceptada 10/10,
  un solo peldaño re-escrito.
- Gana a nada por 91,6 puntos y a todo con sonda completa
  (60,58%) por 39,4 puntos usando 96 etiquetas en vez de
  600: heredar la escalera y corregir solo el coeficiente
  compra más que re-elaborar desde vida escasa, porque el
  error de fase al re-elaborar se compone y la tabla
  corregida no.
- Puerta de corrección: 5/5 cláusulas. **POSITIVO**.

## Secundario (ley nivel 5: 2->3, offset [2,5,1,4])

Candidato nivel 4 90,85% (la ley 4 no cambió; mínimo 8,45%,
la semilla atrapada de siempre), nivel 5 8,35% azar.
Corrección con 96 etiquetas nivel 5: nivel 5 **90,79%**,
coeficiente exacto 9/10 —la semilla atrapada en nombres/
offset no se rescata corrigiendo arriba—. Todo con sonda
nivel 5: 54,85%. Barajado nivel 5 8,37%, constante 8,58%.

## Transcripción exacta semilla 7 (principal)

- Nivel 4 OOD: candidato `clase 3`, corrección `clase 11` ✓
  (verdad `clase 11`); candidato `clase 10`, corrección
  `clase 1` ✓; candidato `clase 10`, corrección `clase 11` ✓.
  Prompts exactos en results.json.
- Nivel 5 OOD: corrección acierta ambos (`clase 3`, `clase 7`),
  candidato falla ambos.
- Fuera de mundo 5/5 RECHAZADO, cero alucinación.

## Límites sin maquillar

La corrección usa etiquetas altas: ya no es "sin sonda", es
señal mínima declarada (96). La familia A + cB y el peldaño
afectado se conocen de antemano: elegir entre 12 coeficientes
es mucho más fácil que descubrir una ley nueva; no probado
deriva de forma (no solo coeficiente), dos peldaños a la vez
sin saber cuál, ni detección sin ninguna etiqueta —esa quedó
medida imposible aquí—. Mundo a medida de la simetría
circular, tablas densas 12 clases, cinco peldaños no son
lenguaje, supervivencia derivada, óptimo local ~1/10 sin
ancla y su error se compone.

## MCP: uso y fricción

Uso real: validate_plan kind='lateral' 17/17 antes de medir
(primer intento 16/17: faltaba la frase de presupuesto de
bytes; corregido el PLAN antes de medir, no la puerta),
server_info y round_status solo lectura. Fricción conocida:
el servidor exige el venv del workspace.

## Veredicto y siguiente pieza sin encolar

NEGATIVO sin señal alta —la información no está abajo— y
POSITIVO 5/5 la corrección mínima: 96 etiquetas restauran
nivel 4 y 5 al 100% OOD re-escribiendo un solo peldaño,
ganando a re-elaborar con 600. Siguiente sin encolar: deriva
de forma o de dos peldaños sin saber cuál (detección con
señal mínima por peldaño), ancho mayor, o las tres puertas
en la semilla larga si la cadena lo elige.
