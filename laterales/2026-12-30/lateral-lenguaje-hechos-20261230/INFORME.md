# Pieza 3 lenguaje abierto: excepciones + hechos tabla minima + composicion

Antonio 2026-12-30 04:46 CET, plan lenguaje abierto.
Todo con MCP: `validate_plan` kind='lateral' 17/17 antes de
medir (mas server_info y round_status de solo lectura;
ronda 187 en curso segun round_status, intacta, nada
encolado, sin push). Puerta en PLAN.md, declarada antes y
no movida. Sin retorno necesario: POSITIVO a la primera.

## Facil

La ley deduce, el hecho se anota, y juntos componen. Con
96 palabras, una ley de relacion con 2% de pares excepcion
y un hecho arbitrario por entidad (como una capital), el
aprendiz vive 800 relaciones y los hechos de 72 entidades.
Su artefacto: codigos + ley descubierta + tabla minima con
solo las ~18 excepciones vividas y los 72 hechos vividos,
190,2 B en total. Con eso compone hecho+ley y
hecho+hecho+ley nunca vividos al 98%, y ante un hecho nunca
vivido se abstiene en vez de inventarlo. La tabla que
memoriza toda la vida pesa 3332 B (17,5x) y compone al
12%: memorizar no compone.

## Cifras (medias 10 semillas, sellado)

| Brazo | Nivel 1 | Excepciones re-preg. | Hechos vividos | Prof. 2 | Prof. 3 | Bytes |
|---|---:|---:|---:|---:|---:|---:|
| A solo ley | 98,10% | 0% | 1,25% | 9,35% | 9,72% | 51 |
| B ley+tabla minima | 98,20% | 100% | 100% | 98,21% | 98,25% | 190,2 |
| C tabla completa | 8,40% | 9,90% | 100% | 12,23% | 12,23% | 3332 |
| D revuelto mismos bytes | 98,12% | 8,20% | 2,36% | 9,43% | 9,04% | 190,2 |
| constante | — | — | — | — | 8,45% | — |

- Coeficientes de la ley exactos en 10/10 semillas.
- Rechazo/abstencion de B ante hechos nunca vividos: 100%.
- Nivel 1 en el techo (~98%): el 2% que falta son
  excepciones nunca vividas, imposibles de saber.
- I (profundidad 3 menos revuelto, por byte) = 469,0;
  alcance = 5402,6 preguntas deducibles/byte.
- Determinismo repetido identico salvo CPU (~1,7 s).

## Puerta

POSITIVO 5/5: ley >=95% y coeficientes >=80% semillas;
excepciones >=90% B y <=20% A; hechos >=95% B, <=20% A y
rechazo >=95%; composicion prof.2 >=90%, prof.3 >=85% y
A prof.3 <=20%; revuelto/tabla/constante <=20% en prof.3
y bytes_B <= bytes_C/10 con entradas solo vividas.

## Limite honesto

Codigos atados por sondas, no desde frases reales (otra
pieza del plan); hecho arbitrario tipo capital, no hecho
real con contexto; familia de ley lineal modular buscada
declarada; mundo cerrado de 96 palabras, no espanol
abierto; composicion de una sola relacion, no gramatica
abierta. La tabla minima paga solo lo vivido: hecho o
excepcion nunca vividos no se deducen, se rechazan o se
fallan en el techo. Siguiente pieza sin encolar: hechos
con contexto y excepciones que cambian con el tiempo.
