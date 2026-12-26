<!-- NOTA PREPARADA 2026-12-26, NO APLICADA: el árbol del repo estaba
     ocupado por la ronda 187 (roadmap.md modificado en el árbol).
     Aplicar al cerrar 187, trasplantando sobre el main de entonces,
     como sección nueva tras §27 (numerar según el estado al aplicar),
     preservando historia y cifras. Sin commit/push por la lateral. -->

## 28. De lo concreto a lo simbólico: elaboración en capas (2026-12-26)

Pregunta de Antonio el 2026-12-26, en sus palabras: «La elaboracion de
lo observado hasta el pensamiento simbolico seria aplicable a wsplang?
Las capas del llm de lo concreto a lo simbolico», y «Anota en el
roadmap y lanzalo». Marco que la trajo, solo como marco: en Martorell,
ante un tronco con marcas como ojos, Antonio dijo «Parecen ojos en el
árbol, el ojo es la conciencia», tras ver la Torre de les Hores de
Francesc Pujols y su escala de la vida forjada en la reja. La
correspondencia con un LLM: abajo lo concreto (token, presencia,
vecino inmediato), en medio relaciones (quién hace qué a quién),
arriba lo simbólico (intención, analogía); la escalera emerge porque
predecir obliga a subirla.

**Dónde estamos medido.** El organismo semilla está en el primer
peldaño: observa, interactúa y anota lo aprendido, sin trampas (el
aprendiz no sabe qué orden busca). Lo simbólico, hasta hoy, lo hemos
puesto nosotros: la fase 8 del camino del entrenamiento estándar
(2026-12-25) cruzó exacta y 100 % OOD solo cuando la representación ya
contenía la ley de composición (base dada, no descubierta); el bloque
looped escrito (2026-12-26) compone 100 % OOD con supervivencia plena
y cero dolores en 160 B, pero la ley va escrita, no aprendida; el
transpilador a pesos (2026-12-25, PARCIAL) compila la especificación
al 100 % held-out mientras store y MLP memorizan. La pieza que falta
es que el organismo **elabore** lo observado hasta símbolo sin recibir
el símbolo hecho.

**Lateral con puerta, lanzada el mismo día fuera de la cadena**
(scratch `lateral-elaboracion-simbolica/`, puerta declarada antes de
medir y validada con el MCP `validate_plan kind='lateral'` 17/17;
ronda 187 intacta, nada encolado). Mundo: 48 símbolos con valor oculto
en Z12 (4 alias por valor), clase (v(x)+v(y)) mod 12 sin dar la ley;
1200 experiencias con ruido 5 % sobre el 75 % de parejas; held-out
576 parejas nunca vividas; 20 semillas; bytes que viajan contados del
artefacto. Brazos: tabla concreta; relación por analogía de fila sin
crear símbolo; símbolo aprendido agrupando lo intercambiable en
contexto vivido y aprendiendo la tabla código x código; constante,
revuelto, pieza apagada y estructura dada (códigos verdaderos, tipo
fase 8) como controles. **Veredicto POSITIVO en la puerta literal,
9/9 cláusulas**: símbolo aprendido 99,8 % held-out (mín. 98,1 %) con
113 B y 0,19 dolores/100, frente a tabla 7,7 % con 1740 B (en
held-out degenera a constante), relación 70,1 % pagando la tabla
entera, constante y revuelto 7,7 %, pieza apagada igual a la tabla
cifra a cifra, y estructura dada 99,9 % con 112 B. Descubrió 12
códigos en 19 de 20 semillas sin que se le diera el número. Es decir:
en este mundo el símbolo no hizo falta recibirlo; se elaboró
viviendo, y la capa simbólica además comprime 15x frente a guardar lo
concreto.

**Límites, declarados.** Estructura de arquitectura dada: el sesgo
genérico «lo intercambiable en contexto es lo mismo» y la forma
factorizada código-pareja; no la ley, ni Z12, ni los alias, pero el
sesgo encaja exactamente con un mundo de alias exactos, donde la
intercambiabilidad es observable sin ambigüedad. En lenguaje los
símbolos no son alias exactos ni las filas coinciden: no demuestra
lenguaje ni escala, ni que la capa gane en el mundo de la cadena
(deriva larga, herencia), que sería otra puerta con la entera como
no-regresión. Candidatas sin encolar, la cadena elige: alias parciales
o dependientes de contexto (¿degrada con gracia o colapsa?), y capa de
códigos descubiertos en el mundo de la semilla.
