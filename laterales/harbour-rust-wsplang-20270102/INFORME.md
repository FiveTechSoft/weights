# Transpilador Harbour -> Rust usando WSPLang, con LLM (2027-01-02)

Lateral fuera de cadena; ronda 187 intacta, nada encolado, sin push
(staging listo para tarjeta). Antonio: "crea un transpilador que
convierta lenguaje Harbour en lenguaje Rust usando wsplang" y
aclaro: "LLM que recibe Harbour y traduce a Rust".

Facil: dos traductores y un juez. El LLM local (Qwen2.5-0.5B)
recibe el programa Harbour y propone Rust; WSPLang no se fia: lo
compila con rustc, lo ejecuta y compara la salida byte a byte. Si
el LLM falla, retorno al ultimo positivo: el transpilador cuyas
reglas viven en pesos aprendidos en forma cerrada (ridge, sin
gradiente ni donante) desde programas Harbour vividos; cada nodo de
un programa nuevo se despacha a traves de esos pesos y lo nunca
vivido se abstiene en vez de adivinar.

## Puerta declarada antes de medir (PLAN.md, MCP validate_plan
## valido 17/17 antes de medir; validate_syntax PASS)
- 12 programas Harbour sellados, escritos antes de implementar,
  nunca vividos por los pesos: transpilados por pesos, compilados
  con rustc, stdout byte-exacto frente a salida esperada derivada a
  mano de la semantica Harbour (sin oraculo Harbour en la VM).
- Despacho sellado >= 99 %; controles revuelto y constante <= 30 %.
- Abstencion 100 % en CLASS, USE/DBF, macro & y codeblocks.
- Parche de una regla como delta disperso y rollback byte-exacto.
- Determinismo byte-identico. LLM solo medido sin umbral inventado;
  hibrido (LLM verificado o retorno a pesos) debe cerrar 12/12.

## Retorno y correccion
V1 NEGATIVA honesta: 1/12 (el recorrido del AST no descendia en
listas de argumentos y casi todo constructo parecia nunca vivido;
despacho 98,97 %). Correccion del recorrido y de ++ sobre STATIC:
11/12 (mod es palabra reservada en Rust). Correccion unica
(modulo): 12/12.

## Resultados (results.json)
- Pesos: 12/12 sellados compilan y salida byte-exacta; despacho
  385/385 nodos (100 %); revuelto 10,6 %; constante 0,8 %.
- Abstencion 4/4; parche delta 14 entradas no nulas, rollback
  SHA-256 byte-exacto; determinismo 12/12; tests 9/9, ruff limpio.
- Bytes: pesos int8 2.915 B frente a tabla explicita 1.096 B: aqui
  los pesos NO comprimen (53 constructos, matriz densa); se declara.
- LLM solo (Qwen2.5-0.5B local, greedy): compila 3/12, salida
  exacta 0/12. Propone Rust plausible pero roto (recursion de
  clausura, ? sin traducir, let a[2] = 99). Hibrido: 12/12 exactos,
  los 12 por retorno al transpilador por pesos; ninguno del LLM
  paso la verificacion. El LLM propone, WSPLang verifica y corrige:
  sin el juez, el LLM solo no entrega ni un programa correcto.

## Limites honestos
Subconjunto declarado: FUNCTION/PROCEDURE, LOCAL/STATIC, IF/DO
WHILE/FOR/FOR EACH/DO CASE, arrays 1-indexados, hashes, cadenas,
logica .AND./.OR./.NOT., = por prefijo frente a == exacto, y 25
builtins. Sin DBF, GUI FiveWin, clases, macros, codeblocks ni
preprocesador #command: eso se abstiene, no se transpila mal en
silencio. Salidas esperadas derivadas a mano, sin oraculo Harbour;
convencion ? = linea terminada en salto, valores separados por un
espacio. Plantillas dadas por el disenador; la ley de despacho vive
en Python+numpy y el .wspl declara y protege. El LLM es un 0.5B
local en CPU: propone, no manda; sin verificacion su Rust no es
fiable. Esto no es paridad HarbourRust (2.010 sondas, ERP, GUI,
CDX): es el transpilador con WSPLang en el bucle y el LLM verificado.
Siguiente sin encolar: reparacion LLM con error de rustc en el
prompt, y ampliar subconjunto (codeblocks, clases) con su puerta.
