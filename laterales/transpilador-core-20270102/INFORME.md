# Transpilador Harbour -> Rust sobre TODOS los .prg de harbour/core (2027-01-02)

Lateral fuera de cadena; ronda 187 intacta, nada encolado, sin push
(staging listo para tarjeta). Antonio: "Ahora con todos los prg de
harbour/core", tras "mientras haya fallos sigue mejorandolo" y
"usa los fallos para mejorar el transpilador usando wsplang con mcp".
Todo con MCP: validate_plan valido 16/16 antes de medir;
round_status consistente, siguiente 188.

Facil: los 270 .prg de harbour/core (268 tests + 2 contrib, clon
en /tmp, codigo ajeno NO copiado al repo) por el transpilador.
Cada uno: transpile WSPLang, rustc compila el Rust; donde hbc
compila el input y ambos ejecutan (stdin vacio, timeout 5 s, cwd
aislado), salidas comparadas por tokens con numeros por valor.

## Censo inicial -> final (retorno y correccion, 4 rondas)
Inicial: ok_tokens 12, ok_rustc 3, mismatch 2, rustc_fail 25,
abstain 226, hang 2. Cobertura (transpila + rustc ok) 17/270.
Final: ok_tokens 24, ok_rustc 15, mismatch 14, rustc_fail 3,
abstain 214, hang 0. Cobertura 53/270 (+36, puerta era +30).
Despacho por pesos 2674/2674 nodos; determinismo en los emitidos.

Mejoras desde los fallos, una clase por ronda:
1. Comentarios /* */ (el preprocesador borraba el cierre: 26
   ficheros), preprocesador condicional #ifdef/#ifndef/#if/#elif/
   #else/#endif, #define con parametros, #undef, IIF perezoso
   (recursion infinita en recursiv.prg), variables implicitas y
   anidadas declaradas, QOut/QQOut y builtins puros, funcion
   desconocida abstiene honesto, PRIVATE/PUBLIC/PARAMETERS,
   REQUEST/QUIT, ??, cadenas [..], elementos vacios {,},
   func:main vivido, incdec sobre indice.
2. SET consola no-op declarado (DBF/impresora abstiene), Set()
   funcion, SWITCH/ENDSWITCH con EXIT, MEMVAR, INIT/EXIT
   FUNCTION, codeblocks {|x| ...} con Eval/AEval (captura por
   copia, declarado), asignacion como expresion, #command/
   #translate sin uso se descartan (si se usan, abstencion),
   guarda anti-cuelgue del parser, PROC/FUNC abreviados.
3. Fusion top-level + PROCEDURE Main, LOCAL a[7], declarar toda
   variable leida, operador # (distinto), #elif, mas builtins.
4. WHILE sin DO, postinc sobre indice en expresion, CURDIR real,
   AIns/ADel y builtins puros de fichero/tipo.

## Cero regresiones
Las 50 pruebas anteriores siguen 50/50 tokens, despacho 1198/1198,
revuelto 7,2 %, constante 1,9 %. Tests del transpilador 13/13
(2 nuevos: codeblock/switch/preprocesador, IIF perezoso; la sonda
de abstencion de codeblock se sustituyo por SET ALTERNATE porque
codeblock ya se soporta). Ruff limpio. Abstencion 3/3 en
clase/DBF/macro.

## Lo que queda fuera, honesto (214 abstenciones)
GUI @ SAY/GET 46, clases/metodos con : 31+, #command/#translate
usados 19, macros & 12, DBF USE/DBCREATE/FIELD 26, resto
sintaxis/SET impresora/funciones GUI o de fichero. Mismatch 14:
fechas/horas/segundos, formato de numeros con relleno, ProcName/
ProcLine, fichero sin Main (statics2) y similares declarados;
no se maquillan como ok. rustc_fail 3 restantes.
Bytes: pesos int8 4.488 B frente a tabla de reglas 1.410 B:
los pesos no comprimen, declarado como antes. Plantillas dadas,
ley de despacho en Python+numpy, .wspl declara y protege.
Oraculo hbc (HarbourRust), no Harbour 3.2.
Siguiente sin encolar: #command usado y clases con su puerta.
