# Lenguaje integrado real: codigos desde frases reales (2026-12-30)

Antonio siguiente, objetivo WSP-Lang+MCP 1.0, todo con
MCP (`validate_plan` 17/17 antes de medir en el plan y en
cada correccion, mas `server_info` y `round_status`;
ronda 187 intacta, nada encolado, sin push ni commit).
Puerta en PLAN.md, declarada antes y nunca movida.

## Facil

La bicicleta con ruedas de verdad todavia no pedalea
entera. El codigo atado viviendo frases reales deduce la
palabra enmascarada (40% contra azar 12,5%) y los hechos
componen absteniendose ante lo nuevo, pero al agrupar
las palabras en familias duras se pierde un tercio, y la
ley que depende de la familia paga dos palabras por
pregunta. Con 6-8 familias la ley llega a 55-64%, pero
un grupo gigante sesga la salida y hasta adivinar la
clase frecuente acierta ~30%: el control no baja de la
puerta. Veredicto honesto: principal NEGATIVO, mejor
correccion PARCIAL, ninguna POSITIVA. No se maquilla.

## Como

945 frases reales en espanol de los informes 26-29 dic,
80% vida / 20% sellado por semilla, vocabulario medio
132,4 palabras. Codigo PPMI+SVD 16 solo desde frases de
vida, comprimido pq4x16 libro int4 a 3,09 B/palabra.
Grupo verdadero = k-means del codigo real sin comprimir;
ley sobre ese grupo con primitiva modulo 3; motor agrupa
lo decodificado, descubre asignacion y coeficientes,
anota hechos/excepciones vividos, compone profundidad
2/3 y se abstiene ante hecho nunca vivido. Bytes enteros
contados; controles revuelto mismos bytes, frecuencia y
constante; 10 semillas, determinismo identico.

## Serie retorno y correccion (misma puerta siempre)

| Pieza | Enmasc. | Pureza | Nivel1 | Prof3 | Frec. prof3 | I | Veredicto |
|---|---:|---:|---:|---:|---:|---:|---|
| principal 12 fam. | 40,05 | 66,81 | 39,58 | 41,72 | 17,43 | 14,8 | NEGATIVO |
| c1 coseno | 40,15 | 62,38 | 38,87 | 43,36 | 9,50 | 17,6 | NEGATIVO |
| c2 excepcion confirmada | 40,25 | 66,81 | 37,64 | 38,10 | 17,20 | 41,1 | **PARCIAL** |
| c3 6 familias | 39,65 | 80,00 | 64,28 | 63,21 | 35,60 | 49,0 | NEGATIVO controles |
| c4 primitiva mitad | 39,60 | 80,00 | 63,77 | 62,25 | 31,60 | 49,8 | NEGATIVO controles |
| c5 grupos equilibrados | 39,60 | 33,52 | 20,32 | 21,07 | 17,08 | 14,9 | NEGATIVO |
| c6 8 familias | 39,70 | 73,72 | 51,99 | 51,39 | 30,22 | 37,9 | NEGATIVO |
| c7 coeficientes impares | 39,70 | 73,72 | 53,39 | 53,73 | 27,77 | 46,4 | NEGATIVO |
| c8 coeficientes reparten | 39,70 | 73,72 | **55,14** | 54,21 | 31,27 | 41,3 | NEGATIVO controles |
| c9 preguntas equilibradas | 40,70 | 73,72 | 42,75 | 38,45 | 23,48 | 32,3 | NEGATIVO |

Hechos vividos, excepciones re-preguntadas y abstencion
100% en toda la serie salvo c5. Enmascarada revuelto
13,9-16,25%, frecuencia ~13%, constante ~12%: el codigo
real deduce contexto sellado en todas las piezas.

## Lo aprendido, medido

1. Anotar solo excepcion confirmada dos veces: tabla
   491,6 -> 5,7 entradas, bytes 2106,9 -> 649,2, I
   14,8 -> 41,1 sin perder hechos ni excepciones.
   Anotar ruido no es aprender.
2. Familias gruesas suben pureza y ley (6 fam.: 80,00%
   y 64,28%) pero la salida hereda el sesgo del grupo
   gigante: frecuencia ~30-36%, control imposible bajo
   20% con preguntas por palabra uniforme.
3. Equilibrar grupos destruye la pureza (33,52%): las
   familias reales son desiguales de verdad.
4. Equilibrar preguntas por familia desenmascara la
   cifra: nivel 1 cae 55,14 -> 42,75%; parte del acierto
   era el grupo gigante facil.
5. El cuello no es comprimir (3,09 B/palabra, enmascarada
   40%) ni hechos/abstencion (100%): es el grupo duro.
   El codigo real guarda vecindario suave; cortarlo en
   familias pierde lo que la ley necesita.

## Limite honesto

La ley depende del grupo del codigo real sin comprimir,
forma declarada: se probo si el codigo real comprimido
conserva el vecindario que una ley de familias necesita,
no que el espanol abierto tenga esa ley. Corpus real
pero pequeno y tecnico, hecho tipo capital sin contexto.
Siguiente pieza sin encolar: lectura suave de la ley
(posterior sobre familias desde el codigo decodificado,
sin corte duro) o corpus mayor; la cadena elige.

Ficheros: PLAN.md y PLAN-CORRECCION*.md, experiment*.py,
results*.json, mcp_validate*.py/.json, MCP-PROPUESTA.md.
