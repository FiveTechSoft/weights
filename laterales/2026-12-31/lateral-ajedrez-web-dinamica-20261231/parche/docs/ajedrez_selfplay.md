# Ajedrez contra sí mismo: aprender de las propias partidas

¿Puede WSP-Lang jugar al ajedrez contra sí mismo y aprender
de sus propias partidas? Sí, en miniatura verificada. Y sí:
**puede modificar sus pesos de forma dinámica conforme
aprende**. En la página dinámica de este libro
(`ajedrez-dinamico.html`, nivel online D: corre en tu
navegador) los 8 pesos se reescriben tras cada partida.

## Lo más simple

Un jugador con evaluación lineal de 8 rasgos dados (conteo de
P, N, B, R, Q, avance de peones, centro, jaque) y pesos
iniciales cero: al principio mueve al azar. Juega contra sí
mismo, anota sus posiciones y el resultado final, y reescribe
los pesos con ridge en fórmula cerrada (sin gradientes, sin
maestro). Nadie le dice cuánto vale una dama: sale de sus
resultados.

## Medido (lateral 2026-12-31, sellado)

Tras 600 partidas propias (3 generaciones × 200) descubrió
solo el orden Q > R > N > B > P y que empujar peones gana.
En 40 partidas selladas por cruce: 100% contra aleatorio,
75% contra sus pesos revueltos (mismos 16 bytes), 61,25%
contra la base material clásica dada. Artefacto: 16 bytes.

## Probarlo

- Online dinámico: abre `ajedrez-dinamico.html` en este libro
  y pulsa «Jugar y aprender»: ves la partida y las barras de
  pesos moverse tras cada partida.
- En tu máquina: `python3 examples/chess_selfplay.py --quick`
  (solo stdlib) o sin `--quick` para la medición completa.

## Límite honesto

Reglas simplificadas declaradas: sin enroque ni captura al
paso, promoción a dama, tope 80 medias jugadas con
adjudicación por material. Voraz a 1 jugada, forma de rasgos
dada con valores descubiertos. Fuerza de patio, no de motor;
contra un humano o un motor no está demostrado nada. Los
pesos dinámicos son los de esta evaluación miniatura, no los
de un LLM grande: la lección es el mecanismo —jugar, anotar,
reescribir pesos en forma cerrada, verificar sellado— que es
el mismo patrón de WSP-Lang.
