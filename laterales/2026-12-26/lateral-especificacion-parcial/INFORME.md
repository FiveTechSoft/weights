# Lateral especificación parcial (2026-12-26): NEGATIVO en la puerta literal

Orden de Antonio 2026-12-26. Fuera de la cadena, ronda 187 intacta, sin
commit ni push, repo sin tocar. Puerta en PLAN.md antes de medir, MCP real
validate_plan kind='lateral' 17/17 por stdio. Evidencia: experiment.py,
results.json. CPU 2,8 s.

## Mundo y diseño
48 símbolos, valor oculto Z12, 4 alias/valor, clase (v(x)+v(y)) mod 12
sin dar la ley, held-out OOD 576 parejas nunca vividas, ruido vida 5%,
20 semillas, misma vida por brazo. Lo escrito parcial = códigos
verdaderos de 24 símbolos (2 alias/valor), sin tabla de composición;
residuo elaborado viviendo: asignar los otros 24 por intercambiabilidad
anclada y aprender tabla código x código. Curva en 50/100/200/400/800/
1200 experiencias. Bytes honestos con especificación: candidato 130 B
(16 cabecera + 30 escritos + 12 aprendidos + 72 tabla), elaborar todo
113 B a 1200, compilar todo 42 B, tabla 1740 B.

## Curva held-out (media 20 semillas)
| experiencias | elaborar todo | candidato parcial | candidato error | tabla |
|---|---|---|---|---|
| 50 | 8,3% | 8,7% | 8,3% | 8,3% |
| 100 | 7,8% | 9,6% | 8,5% | 7,8% |
| 200 | 8,2% | 12,0% | 9,5% | 8,0% |
| 400 | 15,3% | 19,6% | 14,6% | 7,8% |
| 800 | 88,4% | 88,6% | 60,7% | 7,7% |
| 1200 | 99,8% | 99,9% (mín 99,0%) | 63,2% | 7,7% |

Compilar todo 100% con 0 experiencias. Constante 7,7%, revuelto 8,4%,
pieza apagada = tabla cifra a cifra en todos los checkpoints.

## Puerta literal: NEGATIVO (3/9)
No cruza: candidato ≥90% en ≤400 (cruza a 1200, igual que elaborar
todo); superar en ≥10 puntos (máx +4,3 a 400); experiencias ≤ mitad;
dolores ≤10 en cruce temprano; robustez error ≥85% (63,2%); controles
≤25% por especificación alterada (99,9%, ver abajo). Sí cruza: bytes
130 ≤4096 y ≤1,5x113; pieza apagada; compilar todo ≥99%.

## Qué se aprende (mecanismo medido)
- Escribir los códigos de la mitad NO ahorra vida: el cuello no es
  asignar símbolos a códigos, es aprender la tabla código x código
  (144 celdas) viviendo; hasta ~800 experiencias casi ninguna celda
  tiene evidencia suficiente y ambos brazos están en el azar. La
  especificación parcial útil tendría que escribir la FORMA de la
  composición (p. ej. suma modular / circuito looped con huecos), no
  solo el diccionario. Compilar lo sabido solo paga si lo sabido es la
  parte cara de elaborar.
- Lo mal escrito envenena y la corrección declarada no basta: 6/24
  códigos permutados dejan el candidato en 63,2% a 1200 pese a la
  regla de corrección por fila; los símbolos asignados a códigos
  erróneos contaminan la tabla aprendida.
- Incidente de diseño declarado: el control «especificación alterada»
  (permutar todos los códigos escritos) da 99,9%, idéntico al candidato,
  porque permutar códigos consistentemente y reaprender la tabla es un
  renombrado, no un error: el control no prueba que se lea lo escrito
  cuando la tabla se aprende. Solo probaría algo si la tabla también
  estuviera escrita. Puerta no movida: cláusula 7 falla tal como se
  declaró.

## Límites y siguiente pieza (sin encolar)
Alias exactos, mundo de un nivel; en lenguaje lo realista de saber de
antemano es más forma (sintaxis, composición) que diccionario completo,
lo que según esto es justo lo que habría que compilar. Siguiente pieza
propuesta: especificación parcial de FORMA —circuito de composición
escrito con valores/códigos como residuo, y variante con tabla escrita
parcialmente— contra elaborar todo, con control alterado sobre la forma
(ahí sí debe caer) y corrección de error más fuerte o desconfianza
graduada en lo escrito.
