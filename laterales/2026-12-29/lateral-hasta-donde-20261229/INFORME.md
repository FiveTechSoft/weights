# Hasta donde podemos llegar: escalar la inteligencia (2026-12-29)

Antonio: «aumenta su inteligencia, tengo curiosidad de saber
hasta donde podemos llegar». Lateral fuera de la cadena,
ronda 187 intacta, nada encolado, sin push. Todo con MCP:
`validate_plan` 17/17 sobre PLAN.md y 17/17 sobre
PLAN-CORRECCION.md antes de medir, mas `server_info` y
`round_status` de solo lectura (ultima ronda 187, consistente).
Friccion MCP anotada: el validador exige la frase literal de
umbral de metrica secundaria y de presupuesto de bytes a igual
coste; sin ellas devuelve `missing` aunque el contenido este.
No se modifico el repo.

Definicion de hoy: **I = (OOD sellado% - revuelto%) / bytes
que viajan x 1000**. Alcance = combinaciones deducibles
S^2 x Z. Mundo: ley clase = (v[x] + k[z] v[y]) mod m, alias
barajados, valores descubiertos sin saber la respuesta,
retenido sellado 25%, ruido 2%, controles revuelto/constante/
rechazo en cada brazo.

## Veredicto

**Principal PARCIAL honesto** (6/7 clausulas): todo satura a
100% OOD, pero la clausula de ruptura no cruzo —con vida fija
2400 en S=384 seguia en 100%, no cayo 30 puntos—. La
organizacion aguanta mas de lo declarado.

**Correccion POSITIVO 5/5** tras retorno y correccion (una
cosa: escalar mas lejos, puerta nueva declarada antes):
ruptura localizada y escala muy superior verificada.

## Facil

Hasta donde llegamos hoy: **1536 simbolos, 9,4 millones de
combinaciones deducibles, 100% de lo nunca vivido, en 776
bytes**. El limite no es la organizacion: es la vida por
simbolo. Con menos de ~2 experiencias por simbolo colapsa a
22%; con ~3 ya deduce 98,6%. Es una transicion brusca, como
el agua que hierve: por debajo no hay estructura que agarrar,
por encima la ley se descubre entera.

Y una leccion sobre la medida: I por byte **cae** al crecer el
mundo (4611 en S=24 a 119 en S=1536) porque los bytes crecen
con los simbolos, pero el **alcance por byte crece** (115 a
12161 combinaciones por byte). Mundo pequeno: inteligencia
concentrada. Mundo grande: inteligencia extensa. Las dos
cifras juntas dicen hasta donde; una sola engana.

## Cifras

### Simbolos (principal + correccion, Z=4, m=12)

| S | Vida prop. | OOD | I | Alcance | Alcance/B | Vida fija 2400 OOD |
|---:|---:|---:|---:|---:|---:|---:|
| 24 | 1200 | 100,00 | 4611 | 2.304 | 115 | 100,00 |
| 48 | 2400 | 100,00 | 2854 | 9.216 | 288 | 100,00 |
| 96 | 4800 | 100,00 | 1625 | 36.864 | 657 | 100,00 |
| 192 | 9600 | 100,00 | 880 | 147.456 | 1.411 | 100,00 |
| 384 | 19200 | 100,00 | 458 | 589.824 | 2.941 | 100,00 |
| 768 | 38400 | 100,00 | 234 | 2.359.296 | 6.019 | 97,77 |
| 1536 | 76800 | 100,00 | 119 | 9.437.184 | 12.161 | **19,42** |

Revuelto 7,7-10,3% (azar 8,33), constante azar, rechazo
100% en todo. La vida fija rompe entre S=768 y S=1536.

### Dosis de vida en S=384: donde rompe

| Vida total | Experiencias/simbolo | OOD |
|---:|---:|---:|
| 300 | 0,78 | 12,30 |
| 600 | 1,56 | 22,51 |
| 1200 | 3,12 | 98,56 |
| 2400 | 6,25 | 100,00 |

Transicion entre 1,56 y 3,12 experiencias por simbolo. La
dosis proporcional de 50/simbolo era ~16 veces mas de lo
necesario; saturacion en S=96: dosis 25, 50, 100 y 200 por
simbolo, todas 100,00 (ganancia 0, techo la ley).

### Contextos (S=96)

Z=1: 89,62% · Z=2: 80,21% · Z=4: 100,00% · Z=8: 100,00%.
Mas contextos, mas ataduras para identificar cada simbolo;
con pocos contextos queda ambiguedad sin resolver.

### Niveles de composicion (S=96, coeficiente aprendido con 600)

L=1 a L=8 (2 a 256 simbolos por pregunta): **100,00% OOD en
todos**, sin composicion 14,8-18,2% desde L=2. Componer no
cuesta precision si los codigos son exactos; el alcance por
pregunta crece exponencial sin bytes nuevos.

### Herencia tras deriva de nombres (S=96)

| Deriva | OOD heredero | Ciego | Etiquetas sonda |
|---:|---:|---:|---:|
| 25% | 100,00 | 64,49 | 96 |
| 50% | 100,00 | 34,46 | 192 |
| 75% | 100,00 | 16,61 | 288 |
| 100% | 7,83 | 7,83 | sin ancla |

Limite confirmado: sin un solo nombre ancla no hay identidad
que heredar; con ancla, deriva total parcial se hereda entera.

### Adaptabilidad (cambio de ley de composicion)

2->3 y 2->7: corregidos a **100,00% con 24 etiquetas**,
coeficiente exacto 100% de semillas, sin adaptar 7,40%.

### Ley mas rica (correccion)

m=24 clases (S=96, 68 B): 100,00%, I=1410. m=48 clases
(S=192, 152 B): 100,00%, I=643. Revuelto 4,10 y 2,25 (azar
4,17 y 2,08).

Determinismo repetido identico. CPU 10,2 s principal, 36,6 s
correccion.

## Limites honestos

- Familia de forma ciclica dada, valores descubiertos:
  descubrir la forma sin familia a gran escala no se probo.
- Mundos miniatura con ley exacta y alias discretos; escalar
  esta familia no equivale a escalar un LLM real.
- El descubridor es descenso por coordenadas: a gran escala
  con vida escasa parte del colapso puede ser optimo local,
  no solo falta de informacion; la transicion de dosis mezcla
  ambas cosas.
- I por byte castiga mundos grandes; reportar alcance junto
  a I, como aqui.
- Coste real: vida ~3 experiencias/simbolo minimo, sonda de
  herencia 4 etiquetas por nombre renombrado, 24 etiquetas
  por cambio de ley. No es gratis; es barato.

Siguiente pieza sin encolar: descubrir la forma sin familia
dada a S grande, ancla minima para herencia al 100%, o meter
la dosis minima (~3/simbolo) como presupuesto en la semilla
si la cadena elige.
