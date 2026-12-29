# Frases con la estructura de la lapida templaria (2026-12-29)

**POSITIVO 6/6 tras retorno y correccion, todo con MCP**
(`validate_plan` 16/16 en PLAN.md y 17/17 en
PLAN-CORRECCION.md, antes de medir; ronda 187 intacta,
nada encolado, sin commit ni push).

Facil: la frase crece como la lapida —centro, dos cadenas
de radios entre raiz de 2, cuadrado girado, estrella de 12
cada quinto, hueco al sur— y cada relacion anadida deduce
lo que la frase no escribe. I = (sellado% - revuelto%) /
bytes x 1000.

| Peldano | Bytes | Sellado | I |
|---|---:|---:|---:|
| F0 centro y circulo | 28 | 0,0% | -68,7 |
| F1 + radio 240 | 51 | 0,0% | -37,7 |
| F2 + cadena /raiz2 | 103 | 15,38% (radios A 100%) | 130,6 |
| F3 + cadena 205 | 154 | 30,77% (radios B 100%) | 187,3 |
| F4 + cuadrado 45 | 227 | 46,15% (vertices 100%) | 194,8 |
| F5 + estrella/hueco | 336 | **100,0%** | **291,9** |
| F6 redundante | 740 | 100,0% | 132,5 |
| Poema sin ley | 396 | 0,0% | -4,9 |
| Revuelto completo | 336 | 1,92% | — |

Principal NEGATIVO honesto: barajar solo los radios dejo
69,23% (cuadrado, estrella y hueco intactos). Correccion
de una cosa, misma puerta: revuelto de todas las
relaciones con los mismos bytes -> 1,92%. Determinismo
repetido identico salvo cpu_seconds. Rechazo 100%.

Frase completa F5 exacta: "Hay un centro y un círculo. El
radio mayor es 240. Cada radio es el anterior entre √2,
tres niveles. Otra cadena empieza en 205 con la misma
relación. Un cuadrado inscrito en el círculo de radio 120
está girado 45 grados. Hay 12 puntos cada 30 grados; la
estrella une cada quinto; el hueco está al sur y el primer
punto al norte." Las demas frases exactas en results.json.

Limite honesto: lector determinista con formato dado, ley
escrita por nosotros en la frase, no descubierta por ella;
inteligencia operativa de esta estructura, no de una frase
en general ni de un LLM real.
