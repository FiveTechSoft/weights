# Lateral lápida-organismo — puerta antes de medir (2026-12-28)

Pregunta de Antonio: cuánta información obtendría nuestro motor
orgánico (semilla WSP-Lang) del dibujo de la lápida de Arjona.
Fuera de cadena, ronda 187 intacta, sin tocar la ronda en curso ni la
cadena, nada encolado, sin commit ni push. Base: informes gráfico e
inteligencia 2026-12-28 (reconstrucción p. 67, no la piedra) y mundo
nuevo alias+contexto POSITIVO 93,9% (2026-12-27).

## Mundo observable, sin trampas
El organismo no recibe coordenadas, radios numéricos, ángulos ni la
ley: solo marcas-token y contexto observable, y anota resultados de
su vida. La geometría genera la verdad por detrás, como el mundo
genera la clase en la semilla; el aprendiz no sabe qué orden busca.

- Mundo principal: 72 marcas = 12 posiciones angulares × 6 radios
  (240/205/169,7/145/120/102,5, cadenas ÷√2), presentadas como tokens
  barajados. Encuentro (a, b, z), z∈{0,1} observable; clase =
  (ángulo(a) + (1+z)·ángulo(b)) mod 12, ley no dada. Alias: las 6
  marcas de un mismo ángulo son intercambiables. Vida 1200
  experiencias sobre 75% de parejas, ruido 5%; retenido OOD: 25% de
  parejas nunca vividas × 2 contextos. 20 semillas, misma vida para
  todos los brazos. Supervivencia derivada como mundo nuevo: energía
  20, comida +1, dolor −3, muerte si ≤0.
- Sonda ÷√2 (cadena de radios): encuentros (marca, paso s∈{0,1,2})
  → nivel de radio alcanzado min(nivel+s,5), nivel no dado. Vida
  sobre 75% de combinaciones; retenido el 25% restante. Mide si
  agrupa marcas por nivel a través de ángulos. Límite declarado:
  sin coordenadas no puede extraer el valor numérico √2, solo la
  equivalencia y el orden de niveles.
- Sonda hueco sur: 4 puestos cardinales × 4 rotaciones, letras
  Alef/Mem/Shin/vacío (sur vacío en orientación base), encuentro
  (puesto, rotación) → letra, vida 75% combinaciones, retenido 25%.
  Mide si deduce orientación y hueco sin ver esa combinación.

## Brazos de comparación
- Base tabla concreta: mayoría por (a,b,z) vivido; lo no vivido, global.
- Candidato elaboración: agrupa tokens intercambiables por acuerdo de
  perfiles vividos (umbral 0,70, ≥3 contextos compartidos, como mundo
  nuevo), tabla código×código×z. Número de códigos no dado.
- Ablación sin contexto: tabla código×código sin z.
- Constante: clase global mayoritaria.
- Revuelto: resultados de la vida barajados, misma elaboración.
- Mundo barajado: asignación ángulo/radios aleatoria por marca, sin
  estructura alias; la elaboración no debe inventar información.
- Estructura dada (techo): tabla con ángulo verdadero, ley no dada.
- Pieza apagada: debe reproducir la base cifra a cifra.

## Puerta
- POSITIVO: candidato ≥90% OOD principal y ≥50 puntos sobre base;
  supervivencia ≥90% y dolores ≤10/100; bytes que viajan ≤4096 y
  ≤ base/2; códigos descubiertos 10–14 (doce posiciones); sonda
  ÷√2 ≥90% y sonda hueco ≥90% en retenido; controles constante,
  revuelto y mundo barajado ≤25%; estructura dada ≥90%.
- PARCIAL: candidato 50–90%, o principal cruzado pero alguna sonda
  <90%, o códigos fuera de 10–14.
- NEGATIVO: candidato <50% o controles >25% (fuga/trampa).
- Métrica secundaria: pureza de códigos frente a ángulo verdadero
  (solo diagnóstico posterior, no usado para aprender), bytes por
  brazo, comidas/dolores por 100.
- Presupuesto de bytes: artefacto candidato ≤4096 bytes.
- Riesgos: sesgo de arquitectura (intercambiable = alias angular)
  encaja con este mundo como en mundo nuevo — se mide si la
  estructura del dibujo es extraíble por la pieza, no que el dibujo
  «contenga» semántica; supervivencia derivada, sin herencia/deriva;
  reconstrucción del libro ≠ piedra; √2 numérico y significado
  sefirot/letras no están en los tokens y no deben aparecer.
- Parada: si algún control >25%, parar y declarar fuga, no ajustar.
- Checkpoint: resultados.json reanudable con conteos por semilla.
- MCP: validate_plan (kind lateral) + round_status usados de verdad
  antes de medir; mejora propuesta en el informe si el uso revela
  hueco.
