# Transpiler over ALL harbour/core .prg files (2027-01-02)

Off-chain lateral; round 187 untouched (sin tocar cadena); nothing
queued (nada encolado); no commit and no push by this agent (sin
push; staging only, parent launches the push card). Antonio asked:
"Ahora con todos los prg de harbour/core", after "mientras haya
fallos sigue mejorandolo" and "usa los fallos para mejorar el
transpilador usando wsplang con mcp".

Facil: los 270 ficheros .prg de harbour/core (268 tests + 2 contrib,
clon en /tmp, codigo ajeno NO copiado al repo) pasan por el
transpilador Harbour -> Rust de WSPLang. Cada uno: transpile,
rustc compila el Rust emitido; donde hbc (HarbourRust, oraculo de
la casa) compila el input y ambos ejecutan sin interactuar
(stdin vacio, timeout), salidas comparadas por tokens con numeros
por valor. Los fallos se clasifican y se usan para mejorar:
retorno y correccion mientras haya fallos corregibles.

## Gate declared before measuring (puerta, umbral numerico)
1. MCP validate_plan (kind=lateral) valid before measuring;
   validate_syntax on harbour_rust_01.wspl; round_status reported.
   Todo con MCP, antes de medir.
2. Census completo: 270/270 .prg intentados y clasificados por
   etapa (ok_tokens, ok_rustc_only, abstain:<clase>, rustc_fail,
   mismatch, hbc_fail, timeout). Ningun fichero sin clasificar.
3. Retorno y correccion: rondas de mejora atacando la clase de
   fallo corregible mas frecuente; puerta nueva declarada por
   ronda en el informe; se para cuando lo restante sea solo
   subconjunto declarado fuera (DBF/GUI/clases/macros/codeblocks/
   #command/interactivo) o la mejora por ronda sea < 3 ficheros.
   La puerta no se mueve: cobertura final >= cobertura inicial
   + 30 ficheros transpilan y compilan con rustc.
4. Cero regresiones: las 50 pruebas anteriores siguen 50/50
   tokens y tests del transpilador en verde tras cada mejora.
5. Controls: shuffled-weights dispatch <= 30 %; abstention 100 %
   on CLASS/USE/macro/codeblock probes; determinism byte-identical.

Limits declared: subconjunto consola sin DBF/GUI/clases/macros/
codeblocks; oraculo hbc no Harbour 3.2; muchos tests de core son
interactivos o usan ficheros: timeout y stdin vacio, declarado.
Plantillas dadas, ley de despacho en Python+numpy, .wspl declara
y protege. Bytes: presupuesto de bytes a igual coste, pesos int8 frente a
tabla de reglas explicita, recountado al final.
Riesgos declarados antes de medir: tests interactivos que cuelgan
(timeout por programa), efectos de fichero (cwd aislado /tmp),
salidas con fechas/horas (mismatch declarado, no fallo del
transpilador).
Retenido OOD: los .prg de core son retenido, fuera de distribucion
de los programas vividos por los pesos.
Control constante: constant-template dispatch <= 30 %.
Checkpoint: results.json por ronda; reanudacion desde el census.
Metrica secundaria: dispatch accuracy >= 99 % en nodos despachados;
brazos: hbc oracle vs transpiled Rust vs controls.
Veredicto: positive only if census 270/270 clasificado, cobertura
+30 o mas, cero regresiones y controles dentro de umbral; parada
honesta si una clase exige mover la puerta.
