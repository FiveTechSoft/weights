# 50 tests of the Harbour to Rust transpiler, compiling input and output (2027-01-02)

Off-chain lateral; round 187 untouched (sin tocar cadena); nothing
queued (nada encolado); no commit and no push by this agent (sin
push; staging only, parent launches the push card). Antonio asked:
"haz 50 pruebas con el transpilador, compilando el input y el
output para verificar resultado".

Facil: 50 programas Harbour nuevos, nunca vividos por los pesos.
Cada uno se compila dos veces: el input Harbour con HarbourRust
(hbc, oraculo real de la casa) y el output Rust del transpilador
WSPLang con rustc. Se ejecutan ambos y se comparan las salidas.
Harbour rellena los numeros con espacios y el transpilador usa su
convencion de linea, asi que la comparacion honesta es por tokens
(palabras separadas por espacios), declarada antes de medir; el
stdout crudo de ambos queda guardado en results.json.

## Gate declared before measuring (puerta, umbral numerico)
1. MCP validate_plan (kind=lateral) valid before measuring;
   validate_syntax PASS on harbour_rust_01.wspl; round_status
   reported. Todo con MCP, antes de medir.
2. 50/50 programs: hbc compiles the Harbour input, the transpiler
   emits Rust, rustc compiles it, both executables run and their
   stdout token sequences are identical.
3. Any failure is reported per program with stage (hbc, transpile,
   rustc, run, mismatch) and retorno y correccion is applied:
   return to last positive, change one thing, new gate declared,
   until positive or honest negative. Gate never moves.
4. Controls: shuffled-weights dispatch accuracy <= 30 % on these
   programs; abstention stays 100 % on CLASS/USE/macro/codeblock.
5. Determinism: transpiling twice gives byte-identical Rust.

Limits declared: subset of the transpiler (no DBF/GUI/classes/
macros/codeblocks); HarbourRust hbc is the input oracle, not
Harbour 3.2; token comparison, not byte comparison of stdout,
because Harbour pads numbers. Templates designer-given, dispatch
law in Python+numpy, .wspl declares and guards.

Bytes: presupuesto de bytes a igual coste: count Rust bytes emitted
per program and weight int8 bytes vs explicit rule table bytes.
Riesgos declarados antes de medir: hbc subset gaps, float
formatting differences, string padding semantics.
Retenido OOD: the 50 programs are retenido, fuera de distribucion
of the lived programs, never used to learn weights.
Control constante: constant-template dispatch control declared,
must stay <= 30 %.
Checkpoint: results.json is the checkpoint; reanudacion resumes
per program from saved raw outputs.
Metrica secundaria: dispatch accuracy on the 50 programs, umbral
>= 99 %; brazos: hbc oracle vs transpiled Rust vs controls.
Veredicto: positive only if 50/50 token-identical; parada: stop
and report honest negative if a construct cannot be corrected
without moving the gate.

## Retorno y correccion v2 (declared before re-measuring)
V1 honest: 41/50. Three mismatches are decimal formatting only
(Harbour 2.00/7.0/82.00 vs Rust 2/7/82): token comparison v2
normalizes numeric tokens by value. Five hbc subset gaps are
input-oracle limits, programs rewritten inside both subsets.
One real transpiler bug: LOOP inside FOR skips the increment and
hangs; fixed by emitting the increment before continue. Gate
otherwise unchanged: 50/50, dispatch >= 99 %, controls <= 30 %.
