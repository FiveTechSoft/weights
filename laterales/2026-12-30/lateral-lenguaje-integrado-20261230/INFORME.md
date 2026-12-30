# Lenguaje abierto integrado: una sola pasada (2026-12-30)

Antonio, 2026-12-30 09:55 CET: lanza la puerta integrada
de lenguaje abierto, todo con MCP (`validate_plan`
17/17 antes de medir, mas `server_info` y `round_status`
de solo lectura; ronda 187 intacta, nada encolado, sin
push ni commit). Puerta en PLAN.md, declarada antes y no
movida. Sin retorno necesario: POSITIVO a la primera.

## Facil

La bicicleta montada pedalea. Rueda, cadena y freno ya
funcionaban sueltos; hoy un solo motor hace todo en una
pasada: comprime el codigo de cada palabra a 2 bytes mas
libro compartido, agrupa las palabras por el codigo
decodificado, descubre que valor tiene cada grupo y la
primitiva escondida mirando las frases vividas, anota
solo los hechos y excepciones vividos, y con eso compone
respuestas nunca vividas absteniendose ante el hecho que
nunca vio.

## Como

96 palabras, codigo oculto 0..11, vector sonda de 16
dimensiones (prototipo de su codigo + ruido 0,25), ley
con primitiva fuera de la gramatica lineal
`y = (xa + 2*xb + 2*z + 6*I(xa mod 3 == xb mod 3)) mod 12`,
excepciones 1,5% de pares, hecho arbitrario por entidad.
Vida: 800 frases de relacion y hechos de 72 entidades.
Motor: pq4x16 libro int4 (indices 192 B + libro 128 B +
escala 16 B = 3,5 B/palabra efectivos), 12 grupos por
k-means sobre lo decodificado, asignacion grupo->valor y
coeficientes descubiertos por reinicios con subida por
intercambios y reajuste, tabla minima con ~12
excepciones vividas y 72 hechos. Bytes enteros que
viajan: 568,3 B de media, contando indices, libro,
escala, centros de grupo, asignacion y ley, y ambas
tablas. Corriente sellada mezclada en una pasada: 1000
preguntas por nivel/composicion, 10 semillas.

## Cifras (medias 10 semillas, sellado)

| Brazo | Nivel 1 | Prof. 2 | Prof. 3 | Excepciones | Hechos |
|---|---:|---:|---:|---:|---:|
| B integrado | **98,64%** | **98,54%** | **98,21%** | **100%** | **100%** |
| D revuelto mismos bytes | 8,81% | 9,30% | 6,11% | 6,40% | 3,47% |
| frecuencia | 8,46% | 8,92% | 8,03% | 7,70% | 5,14% |
| constante | 8,93% | 7,78% | 7,88% | 6,30% | 0,83% |

- **POSITIVO 5/5**: pureza de grupo 100% a 3,5
  B/palabra efectivos; primitiva modulo 3 exacta salvo
  renombrar en 10/10 semillas; nivel 1 98,64% (techo
  ~98,5% por excepciones nunca vividas); hechos 100%,
  excepciones re-preguntadas 100%, abstencion ante
  hechos nunca vividos 100%; composicion profundidad
  2/3 98,54/98,21% nunca vivida; controles <= 9,3% en
  profundidad 3; I = 162,1 con bytes enteros.
- Honesto en la forma descubierta: los coeficientes
  salen equivalentes, no siempre los verdaderos
  (1,2,2,6 en 3 semillas; 5,10,2,6 / 7,2,2,6 / 11,10,2,6
  en el resto, con la asignacion transformada en
  consecuencia). Deducen igual y la particion primitiva
  se conserva: la ley se descubre salvo simetria, como
  en la pieza de primitivas.
- Determinismo repetido identico salvo CPU (~3 s).

## Limite honesto

El vector sonda lleva prototipo por codigo declarado:
el montaje se prueba con codigo atado por sonda, no con
el codigo atado desde frases reales de la pieza anterior
(esa salio positiva suelta al 41,85% sellado; alimentarla
a este motor es la siguiente pieza, sin encolar). Familia
de ley y de primitiva buscadas declaradas: descubre la
asignacion y la particion, no que existen particiones.
Mundo cerrado de 96 palabras, hecho tipo capital sin
contexto, composicion de una relacion: no es espanol
abierto todavia. Lo que demuestra: las tres piezas
positivas no se estorban al montarse; el codigo
comprimido basta para que la primitiva y los hechos
compongan al techo en una sola pasada, con todos los
bytes contados.

Ficheros: `PLAN.md`, `experiment.py`, `results.json`,
`mcp_validate.py`, `mcp_validate.json`, `MCP-PROPUESTA.md`.
