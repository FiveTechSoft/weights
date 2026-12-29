# Informe puzles grandes (2026-12-29)

Antonio: «sigue construyendo mas y mas complejas», «lo mas
complejas que puedas». Compleja 3: Rubik 3x3, Sudoku 9x9
duro y laberinto con ciclos. Todo con MCP: `validate_plan`
17/17 en PLAN.md y 17/17 en PLAN-CORRECCION.md, antes de
medir en ambos casos. Fuera de la cadena, ronda 187
intacta, nada encolado, sin push.

**Veredicto: principal PARCIAL honesto, correccion
POSITIVO (puerta completa tras retorno y correccion).**

Facil: al crecer el puzle la organizacion sigue
deduciendo lo nunca vivido, pero el laberinto con ciclos
rompio al aprendiz que solo muestreaba muros: sin arbol
que fuerce, los atajos imaginados sesgan. Usar las
distancias vividas como restriccion exacta lo rescato,
como en el laberinto perfecto de hoy.

## Cifras (medias 10 semillas, sellado nunca vivido)

| Puzle | Artefacto | Sellado | Revuelto | Constante/tabla | I | Alcance/B |
|---|---:|---:|---:|---:|---:|---:|
| Rubik 3x3 aprendiz | 324 B | 100% pegatina, 100% estado exacto | 16,62% | 26,07% (tabla 324.000 B) | 257,3 | 1,33e17 |
| Sudoku 9x9 duro receta | 6 B | 100% digitos, 24,68 pistas medias | 8,73% | 8,73% (tabla 8.100 B) | 15.211,0 | 1,11e21 |
| Laberinto ciclos receta | 8 B | 100% distancia exacta | 28,5% | 6,5% (tabla 600 B) | 8.937,5 | 1.287 |
| Laberinto aprendiz principal | 66 B | 67,6% distancia exacta | 28,5% | 6,5% | 592,4 | 156 |
| Laberinto aprendiz corregido | 166 B | 98,67% distancia exacta | 28,5% | 6,5% | 422,7 | 62,0 |

I = (sellado% - revuelto%) / bytes que viajan x 1000.

## Detalle por puzle

- **Rubik 3x3**: aprendiz vive 6.000 transiciones de
  paseos aleatorios sin conocer la geometria; las 324
  posiciones (6 giros x 54) quedaron unicas en las 10
  semillas y lo aprendido iguala la permutacion verdadera.
  Mezclas selladas de 20 giros: estado exacto 100%.
  Frente al 2x2 de hoy (I=1.150,7 en 72 B, alcance
  51.030/B): la inteligencia concentrada baja al crecer
  el artefacto, la extensa explota (4,3e19 estados).
  Deducir el estado no es resolver el cubo.
- **Sudoku duro**: 50 puzles 9x9 de solucion unica
  verificada, 24,68 pistas medias, 386 nodos medios de
  busqueda del resolutor; receta de la ley en 6 B deduce
  el 100% de digitos forzados. I enorme porque la receta
  viaja en 6 B: forma dada, no aprendida de vida 9x9;
  otra codificacion de la receta cambia I. Mide deducir
  la ley, no tecnicas humanas.
- **Laberinto con ciclos** 12x12, arbol + 30 muros extra
  abiertos: receta 8 B 100%. Aprendiz principal (85% de
  adyacencias vividas, 224/264, muestreo de
  completaciones, 66 B): 67,6% distancia exacta, error
  medio 0,95 — clausula 3 pedia >= 80%, PARCIAL honesto.
  Correccion de una cosa: las 200 distancias vividas como
  restriccion exacta en busqueda local sobre lo
  desconocido; 98,67% sellado en 166 B (mapa vivido 66 +
  hasta 20 completaciones x 40 bits; media real 10,2
  completaciones consistentes por semilla dentro del
  presupuesto de busqueda, objetivo 0 en 9/10 semillas y
  4 en una, declarado). Frente al laberinto perfecto de
  hoy (aprendiz 99,73% en 26 B, I=3.835,9): los ciclos
  cuestan bytes y busqueda, no imposibilitan.

## Puerta

Principal: clausulas 1, 2, 4, 5 cruzadas; 3 no (67,6 <
80). Correccion con puerta declarada antes y validada
MCP: las cinco clausulas cruzadas, POSITIVO. CPU:
principal 52,0 s, correccion 122,2 s (la busqueda local
es lo caro).

## Limites honestos

Familias dadas en los tres (cada giro es permutacion,
unidades del Sudoku, generador arbol+ciclos); valores
descubiertos en Rubik y laberinto, receta dada en Sudoku
y en la receta del laberinto. Vida abundante en laberinto
(85% de muros + 200 distancias en la correccion).
Distancia exacta no es navegar con sensores; estado del
Rubik no es resolverlo en pocos giros. Siguiente pieza
sin encolar: vida escasa con ciclos, familias propuestas
desde residuos, resolver Rubik sellado buscando secuencia
con lo aprendido.
