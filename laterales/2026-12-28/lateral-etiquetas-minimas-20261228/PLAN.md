# Lateral etiquetas mínimas y cambio de forma (2026-12-28)

Antonio el 2026-12-28 11:57 CET pregunta siguiente, estrategia
retorno y corrección hasta positivo. Último positivo:
corrección mínima ley peldaño alto 100% OOD con 96 etiquetas
(48 elegir coeficiente + 48 validar con rollback), main
012b0b4. Siguiente desde ahí, dos preguntas: (1) ¿cuántas
etiquetas mínimas hacen falta para corregir el coeficiente
2->3 en nivel 4? (2) ¿qué pasa si la ley cambia de forma, no
solo de coeficiente?

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit ni push, nada_encolado, repo weights
intacto, sin tocar roadmap, MCP del repo,
tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo usado por
stdio con validate_plan kind='lateral' antes de medir, más
server_info y round_status de solo lectura. Checkpoint:
results.json. Presupuesto CPU segundos: curva y formas con
miles de ensayos vectorizados y repetición determinismo.

## Mundo y método

Mismo peldaño del positivo: entradas A,B clases 0..11
uniformes (la base niveles 1-3 del positivo era 100,0%, así
que A,B exactos es la condición medida, no una suposición
nueva), salida clase mod 12, ruido de etiqueta 5% reemplazo
uniforme como en la vida del linaje. Ley heredada A + 2B.
Presupuesto de bytes a igual coste: 544 B que viajan, la
tabla del peldaño ya viaja y re-escribirla no añade bytes.
retenido_ood: acuerdo exacto sobre las 144 celdas A,B nunca
usadas para elegir (equivalente a retenido infinito sin
ruido); azar 8,3%. Supervivencia y dolores
metrica_secundaria derivada del acierto nivel 4 como antes,
con umbral metrica_secundaria: dolores <= 15/100 y
supervivencia >= 90% en el brazo corregido.

(1) Curva de etiquetas: totales N en
2,4,6,8,12,16,24,32,48,64,96, mitad elegir coeficiente
entre los 12 de A + cB (empate prefiere el heredado c=2),
mitad validar y aceptar solo si mejora al heredado
(rollback si no), igual que el positivo pero variando N.
4000 ensayos por N, semillas fijas. Mínimo declarado: menor
N con acierto retenido_ood medio >= 85% y coeficiente exacto
aceptado en >= 90% de ensayos.

(2) Cambio de forma en nivel 4, 96 etiquetas 48+48 como el
positivo, 1000 ensayos por forma:
- dentro de biblioteca declarada: intercambio 2A + B;
  producto A + 2B + A*B; umbral A + 2B + 6 si B>=6.
- fuera de biblioteca: A + 2B + (A xor B) mod 12.
Brazos comparadores y controles, misma vida salvo declarado:
- nada: tabla heredada A + 2B, cero etiquetas.
- corrección vieja: solo familia coeficiente A + cB.
- corrección biblioteca: elegir entre familias declaradas
  A + cB, cA + B, A + 2B + e*A*B, A + 2B + 6*[B>=t]
  (47 candidatas, empate prefiere heredada), validar 48 con
  rollback si no mejora al heredado.
- corrección declarada de antemano, solo si biblioteca sale
  NEGATIVO en la forma fuera (retorno y corrección): si la
  validación de biblioteca < 85%, tabla del peldaño por
  mayoría de celda con total <= 600 etiquetas (las 96 más
  504), resto congelado, mismos 544 B.
- barajado control_revuelto: etiquetas de elección
  barajadas en la corrección biblioteca.
- constante: clase de reserva.
Rechazo fuera de mundo 100% exigido en 5 prompts.

## Puertas (declaradas antes, no se mueven)

POSITIVO si todo, umbral_numerico en cada cláusula:
1. Curva: existe mínimo N <= 48 con retenido_ood >= 85% y
   coeficiente exacto aceptado >= 90%; con N=96 se reproduce
   el positivo >= 95%.
2. Forma dentro de biblioteca con 96 etiquetas: corrección
   biblioteca >= 85% en las tres formas y >= nada + 20
   puntos en cada una.
3. Forma fuera: corrección vieja y biblioteca < 85%
   (negativo esperado y honesto: la forma no está en la
   biblioteca) y corrección tabla <= 600 etiquetas >= 85%.
4. Barajado <= 25% y constante <= 25% en forma producto;
   bytes <= 1536; rechazo 100%.
PARCIAL si curva mínimo <= 96 y biblioteca >= 85% en al
menos dos formas dentro, con rechazo 100%.
NEGATIVO en otro caso. Veredicto honesto (veredicto).
Parada declarada (parada): no se ajustan N, formas,
biblioteca, ruido, umbrales ni ensayos tras ver resultados;
principal se repite para determinismo salvo cpu_seconds.
Riesgos: A,B uniformes e independientes aproxima la
distribución real de clases nivel 3; biblioteca declarada
contiene las formas dentro por construcción —eso mide coste
de elegir forma conocida, no descubrir forma nueva—; la
forma fuera con tabla mide coste de memorizar 144 celdas;
cinco peldaños no son lenguaje, supervivencia derivada.
Siguiente pieza sin encolar según dónde rompa.
