# Harbour to Rust transpiler using WSPLang (2027-01-02)

Off-chain lateral; round 187 untouched (sin tocar cadena); nothing
queued (nada encolado); no commit and no push by this agent (sin
push; staging only, parent launches the push card). Antonio asked:
"crea un transpilador que convierta lenguaje Harbour en lenguaje
Rust usando wsplang". Prior own transpiler (2026-12-25, scratch
~/workspace/transpilador, no ELEBEN/KDBF code) reached console+DBF
dialect in Python with no WSPLang in it. This piece builds the
transpiler inside WSPLang with the weight-space mechanism in the
loop: the transpiler's construct-to-template rules are not a
hand-written dispatch table at run time; they are learned in closed
form (ridge, no gradient, no donor) from lived Harbour programs
paired with their correct template choices, compiled into a weight
matrix, and every AST node of a new program is dispatched through
those weights. Unknown constructs abstain instead of guessing.
Editing a rule is a sparse weight patch with byte-exact rollback.
The .wspl program declares and guards the result; the law lives in
Python+numpy and the templates are designer-given, declared.

## Piece
New module engine/harbour_transpiler.py: lexer+parser for a declared
Harbour subset (FUNCTION/PROCEDURE, LOCAL/STATIC, := and compound
assign, ? output, IF/ELSEIF/ELSE, DO WHILE, FOR TO STEP, FOR EACH,
DO CASE, EXIT/LOOP, RETURN, arrays 1-indexed, hashes =>, strings,
numbers, .T./.F., .AND./.OR./.NOT., $ contains, == and = string
semantics, builtins Upper Lower Len SubStr Left Right At Str Val
Empty IIF AAdd ASort AEval is out, Int Abs Min Max Round Chr Asc
Space Replicate AllTrim Trim LTrim RTrim Type ValType);
RuleWeights.learn(lived_programs) fits ridge W from node features
(kind one-hot + context flags) to template ids; transpile(src, W)
dispatches each node through W, abstains (AbstainError) on unknown
kind or low margin, and emits standalone Rust with an embedded
dynamic Value runtime; patch_rule / rollback edit one rule as a
sparse delta. Canonical program programs/harbour_rust_01.wspl;
tests tests/test_harbour_transpiler.py. No new language operations.
Sealed programs: 12 Harbour programs written before measuring,
never used to learn W, expected stdout hand-derived from Harbour
semantics (no Harbour oracle in this VM, declared).

## Gate declared before measuring (puerta, umbral numerico)
1. MCP validate_plan (kind=lateral) valid before measuring;
   validate_syntax PASS on the .wspl; round_status reported.
2. Sealed programs 12/12: transpile through weight dispatch,
   rustc compiles the emitted Rust, stdout byte-exact against the
   hand-derived expected output.
3. Dispatch on sealed nodes: accuracy >= 99 % against the correct
   template; shuffled-weights control (columns permuted) <= 30 %;
   constant-template control <= 30 %.
4. Abstention 100 %: programs using CLASS, USE (DBF), macro &x,
   codeblocks {|| } are rejected with AbstainError, never silently
   mistranspiled.
5. Rule patch: patching one rule changes only its dispatch,
   rollback restores W byte-exact (SHA-256), other rules unchanged.
6. Determinism: transpiling twice gives byte-identical Rust.
7. Bytes reported: int8 weight bytes vs explicit rule-table bytes.
8. Honest limits declared: declared subset only, no DBF/GUI/
   classes/macros/codeblocks/preprocessor #command; expected
   outputs hand-derived, no Harbour oracle; templates designer-
   given; dispatch law in Python+numpy, .wspl declares and guards.
   A negative or partial verdict is reported as such; the gate
   does not move. Retorno y correccion: on failure return to the
   last positive, change one thing, new gate declared first.

## Declaraciones MCP
- Presupuesto de bytes a igual coste: bytes leidos y contados de
  los pesos int8 frente a la tabla explicita de reglas.
- Riesgos declarados antes de medir: subconjunto estrecho,
  salidas esperadas derivadas a mano sin oraculo Harbour, plantillas
  dadas por el disenador.
- Parada declarada si no cruza: veredicto negativo honesto y
  retorno y correccion con puerta nueva, sin mover esta.
- Control constante o sin-cambio declarado: plantilla constante y
  pesos revueltos como controles.
- Checkpoint o reanudacion de la medida declarada: results.json
  guarda cada programa sellado; la medida se reanuda desde ese
  checkpoint.
- Umbral de metrica secundaria declarado: margen de despacho y
  bytes del Rust emitido como metrica secundaria, sin puerta.
- Medida en retenido fuera de distribucion declarada: programas
  sellados nunca vividos (held-out OOD) son la medida principal.

## Aclaracion de Antonio (2027-01-02): LLM que recibe Harbour y
## traduce a Rust
Puerta nueva declarada antes de medir el brazo LLM: un LLM local
(Qwen2.5-0.5B, sin donante de reglas, temperatura 0) recibe el
programa Harbour sellado y propone Rust; su salida se verifica
compilando con rustc y comparando stdout byte-exacto. Se mide el
LLM solo en los 12 sellados (cifra honesta, sin umbral inventado) y
el sistema hibrido: si el Rust del LLM no compila o no acierta,
retorno al transpilador por pesos (ultimo positivo) y el hibrido
debe cerrar 12/12. El LLM propone, WSPLang verifica y corrige.
