# Correcciones para el libro (auditoria C4, 2026-12-31)

Cada afirmacion marcada: [repo] verificada hoy en el repo
en solo lectura, [medido] medida en esta pieza,
[revision] reportada por la revision externa, no verificada
por nosotros en esta pieza.

1. [medido] Impresion por lotes: no es pseudoinversa de
   Moore-Penrose, es minimos cuadrados regularizados
   (ridge, lambda=1e-4). La forma dual
   delta = eta Y X^T (X X^T + lambda I)^-1 da la misma
   solucion regularizada invirtiendo d_ff x d_ff (128)
   en vez de M x M; en float64 interno el error contra la
   referencia es <= 3,1e-9 y en M=3000 tarda 0,0027 s
   contra 0,93 s del primal float32 con inversion
   explicita. Parche preparado en scratch
   (imprint-dual.patch), verificado sobre copias, no
   aplicado al repo hasta el cierre de la 187.
2. [medido] Sudoku: 100/100 son permutaciones nuevas de
   los mismos nueve conjuntos. Sin reimprimir, letras
   a-i 0% y cardinalidades variables 29%. Con impresion
   mixta de 900 pares (300 digitos, 300 letras, 300
   cardinalidades) A=97 B=99 C=97 sellado solape 0, pero
   un alfabeto nunca impreso (mayusculas) sigue 0%: la
   regla se aprende por alfabeto impreso, no es induccion
   independiente del simbolo.
3. [medido] Memoria acumulativa: 100 asociaciones 100%,
   a 500 ya 29/22% en dos ordenes sumando lotes, a 10.000
   13/13%, azar. Reensayo conjunto con eta=50 rescata
   43/35% a 1000 y 12/18% a 10.000. Muro de capacidad de
   un delta 64 x 128, no solo interferencia.
4. [medido] Composicion: abuelo sellado en un forward
   0% con lo impreso al 100%; en dos pasos interrogando
   padre y luego padre del padre, 100% (control revuelto
   6,7%). Memoria composable por iteracion, composicion
   en un forward no demostrada.
5. [repo] Titulo capitulo 7: NanoWSP es un Transformer
   programable de 80.704 parametros, vocabulario ASCII,
   secuencia 32; llamarlo LLM sin mas es impreciso.
   Titulo propuesto por la revision: «Construir y
   programar un Transformer desde cero, sin
   entrenamiento».
6. [repo] Vector de conclusion corregido: README linea
   89 documenta el error de la ultima capa y la
   remedicion sellada GSM8K 43 -> 86, MATH-500 4 -> 33,
   placebo 28 / 1. El libro debe presentar esas cifras
   como las corregidas y las antiguas 87 / 25 como
   primera version con error declarado. No remedido por
   nosotros en esta pieza.
7. [repo] TinyLlama WSP v3: README 99/200 -> 152/200,
   con replicacion Qwen2.5 91 -> 142 y SmolLM2 130 ->
   168 segun README. No remedido por nosotros.
8. [repo] Version: runtime __version__ = 1.0.0 y
   WSP-LANG.md titula 1.0.0, IMPLEMENTED_OPS = 109,
   OPS_ALLOWED = 121; pero pyproject.toml sigue 0.8.3.
   Fuente unica de verdad pendiente: pyproject es la
   pieza que falta, ya dentro del parche de cierre 1.0
   que espera la 187. Existen dos servidores MCP,
   engine/wsplang_mcp_server.py (el usado en cada
   lateral) y engine/wsp_mcp_server.py; el libro debe
   nombrar el primero como entrada y declarar el segundo.
9. [revision] Trasplante delta_to_lora Jackrong sellado
   GSM8K 43 -> 91 y MATH-500 4 -> 35: transporta una
   habilidad aprendida por otro proceso, no la crea.
   El libro debe decirlo asi. No remedido aqui.
10. [medido] Metricas mas alla del numero de condicion
    para imprint: rango efectivo de claves sudoku 13,0,
    valores singulares 26,26 a 0,026, cond(X) 1011,
    error de reconstruccion relativo 0,278, error medio
    por asociacion 1,34 y maximo 3,08, margen medio
    sellado 0,82, ruido relativo 1% en delta sin caer
    de 100% sellado.
