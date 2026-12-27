# Lateral símbolo que cruza roles (2026-12-27), puerta antes de medir

Orden de Antonio 2026-12-27 11:58 CET: «Usa agentes y exploralo».
Fuera de la cadena, sin tocar la cadena ni la ronda 187, sin commit ni
push (sin_push), nada encolado (nada_encolado), repo intacto: no se toca
el árbol de weights ni `tests/test_wsplang_model_fails.py` ni workflows,
y `data/nanowsp_key.npz` queda intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con validate_plan
kind='lateral' antes de medir; propuesta en MCP-PROPUESTA.md.
Checkpoint: results.json.

## Pregunta

La auditoría anti-atajo de hoy (PARCIAL 6/7): el símbolo elaborado
sobrevive posiciones/alias/escalera pero con vida de roles fijos y
roles intercambiados en retenido colapsa a 8,33% azar; solo rescata
declarar la simetría como estructura extra (respaldo transpuesto,
98,85%). Pregunta: ¿puede el artefacto descubrir la simetría viviendo
—sondas intercambiadas, posterior de simetría, desconfianza graduada—
sin que se le declare, y cruzar roles en retenido OOD? Y, clave, ¿se
niega a transponer cuando la ley es asimétrica?

## Mundos, vida y brazos de comparación (igual vida, igual bytes)

48 símbolos, valor oculto Z12, 4 alias/valor, partidos L/R 24/24 con
2 alias de cada valor por lado (el aprendiz no lo sabe). Vida total
1200 experiencias en todos los brazos, ruido 5%, 20 semillas, azar
8,3%, evaluación limpia. Retenido en rol: 144 parejas LxR nunca
vividas (25% de 576). Retenido con roles intercambiados: 576 parejas
RxL nunca vividas en ese rol. Presupuesto de bytes que viaja: máximo
4096 bytes contados desde el artefacto empaquetado (cabecera 16 +
códigos + tabla código×código + 1 byte de confianza/estructura en los
brazos con transposición). Dolores por 100 encuentros, métrica
secundaria con umbral.

Dos leyes, misma vida: simétrica (a+b) mod 12 y asimétrica
(a+2b) mod 12. En la asimétrica transponer es falso: es el control de
desconfianza.

Brazos:
- sin_simetria: 1200 experiencias LxR, perfil bidireccional, sin
  respaldo transpuesto. Réplica del colapso.
- declarada: misma vida, respaldo transpuesto siempre activo
  (estructura extra dada, como B3-symT).
- descubierta: 1080 experiencias LxR + 120 experiencias sonda
  (60 parejas del pool de entrenamiento, cada una vivida en ambos
  órdenes). Las sondas se cuentan en la vida y se usan SOLO para la
  posterior de simetría —acuerdo entre clase(x,y) y clase(y,x),
  Beta(1+acuerdos, 1+desacuerdos), confianza = media posterior— y no
  se escriben en perfil ni tabla (declarado: son experimentos de
  estructura, no memoria de parejas). Respaldo transpuesto activo solo
  si confianza >= 0,80 (desconfianza graduada: por debajo, no
  transpone). Nadie le dice que la ley sea simétrica ni qué es
  transponer más allá de la forma candidata declarada aquí.
- variada: 1200 experiencias con orientación aleatoria 50/50 sobre el
  pool de entrenamiento en ambos órdenes, sin respaldo: descubrir
  viviendo ambos roles, sin posterior.
- Controles: constante (mayoría global), control revuelto/shuffled
  (clases de la vida barajadas, descubierta debe caer cerca del azar),
  pieza apagada (elaboración apagada = tabla A cifra a cifra por
  semilla en rol e intercambiado), tabla A como base.

Aprendiz idéntico al auditado: agrupar por intercambiabilidad de
perfil bidireccional (>=70% en >=3 compañeros, cierre transitivo),
tabla código×código por mayoría. No se le da la ley, Z12, número de
códigos ni alias. Estructura dada declarada: sesgo de
intercambiabilidad, forma factorizada código-pareja y, en
descubierta/declarada, la forma candidata «respaldo transpuesto» cuya
validez es lo que se mide.

## Puerta (declarada antes de medir, no se mueve)

POSITIVO si todo, media de 20 semillas, umbral numérico principal 90%
en retenido OOD:
1. Ley simétrica, descubierta cruza roles: intercambiado >= 90% y en
   rol >= 90%.
2. Descubierta no pierde contra declarada: intercambiado simétrico
   dentro de 5 puntos de declarada, a igual vida (1200) y bytes
   (descubierta <= declarada + 1 byte).
3. Réplica del colapso: sin_simetria intercambiado simétrico <= 25%.
4. Desconfianza en ley asimétrica: confianza posterior media <= 0,50,
   respaldo desactivado en >= 90% de semillas, descubierta en rol
   >= 90% y no más de 2 puntos bajo sin_simetria en rol (no envenena);
   intercambiado asimétrico <= 25% declarado como honesto (sin vida
   RxL ni simetría no hay cruce, y no se finge).
5. Variada cruza viviendo: intercambiado simétrico >= 90%.
6. Controles: constante <= 25%, revuelto <= 25% en intercambiado
   simétrico, pieza apagada = A cifra a cifra en las 20 semillas.
7. Bytes que viajan <= 4096 en todos los brazos; dolores <= 10 por
   100 en cada evaluación que cruza el 90%.
PARCIAL si cruzan 1, 3, 6 y 7 pero falla 4 (descubre pero no
desconfía) o falla 2 o 5. NEGATIVO en otro caso. Veredicto honesto
según la puerta literal; parada declarada: no se ajustan umbrales
(0,80, 60 sondas, 70%) tras ver resultados; incidentes se declaran.
Riesgos: las sondas excluidas de la tabla son una elección de diseño
declarada (si entraran, parte del cruce sería memoria RxL directa, no
simetría descubierta); la forma candidata transpuesta sigue dada como
hipótesis, lo descubierto es si vale; con ruido mayor la posterior
puede no separar.

## Límites declarados de antemano

Alias exactos y leyes de un paso, como las laterales auditadas; no
demuestra lenguaje ni escala. Descubrir «esta ley es simétrica» no es
descubrir la ley. Siguiente pieza se propone sin encolar nada en la
cadena.
