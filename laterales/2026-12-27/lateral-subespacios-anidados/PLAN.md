# Lateral subespacios anidados (2026-12-27), puerta antes de medir

Orden de Antonio 2026-12-27 11:44 CET: «Usa agentes y pruebAlo todo»
(pieza 1 de 4, revisión arXiv de hoy,
~/workspace/research_notes/wsplang-arxiv-20261227/report.md).
Pieza: geometría de la jerarquía, arXiv:2612.36231 (On the Geometry
of Hierarchy, Marin-Llobet et al., 22 dic 2026): la jerarquía se
codifica como subespacios anidados —el subespacio de variación del
hijo contenido en el del padre— y no como direcciones sueltas.
Cifras de los autores, preprint sin replicar; aquí se prueba la
medida en nuestra escalera, no se reproduce su trabajo.
Fuera de la cadena, sin tocar la cadena ni la ronda 187, sin commit
ni push (sin_push), nada encolado, repo weights intacto, sin tocar
tests/test_wsplang_model_fails.py ni workflows.
MCP real del repo (engine/wsplang_mcp_server.py) usado por stdio
validate_plan kind='lateral' antes de medir; propuesta de mejora en
MCP-PROPUESTA.md si el uso revela algo. Checkpoint: results.json.
data/nanowsp_key.npz intacto y sin versionar. No se ejecuta código
de terceros.

Hereda: escalera nivel 2 POSITIVO 6/6 (99,8%/185 B, tabla
8,3%/4215 B, plano código^4 13,0%/2957 B, estructura dada
99,9%/184 B); dos bloques apilados POSITIVO 6/6 (99,76%/201 B que
viajan, 3811 B materializados). Candidato de la revisión con
puerta: contención hijo⊂padre ≥0,8 y ≥0,3 sobre subespacio
aleatorio de igual dimensión y padre barajado, o la geometría no
certifica la escalera.

## Pregunta

¿La escalera elaborada viviendo tiene la geometría que el paper
describe —el subespacio de variación del hijo (pareja de clases
(a,b) de nivel 1) contenido en el del padre (clase de nivel 2
ĉ)— o su geometría es otra (colapso por equivalencia: el hijo no
varía dentro del padre, se identifica con él)?

## Mundo (mismo que escalera nivel 2)

48 símbolos, valor oculto Z12, 4 alias exactos. Leyes no dadas:
nivel 1 pareja (x,y) -> a=(v(x)+v(y)) mod 12; nivel 2 pareja de
parejas ((x,y),(u,w)) -> (a+2b) mod 12. Vida única dos fases,
misma corriente todos los brazos: 1200 experiencias de parejas
(75% de parejas) + 1200 de parejas de parejas (componentes de
parejas de entrenamiento), ruido 5%. Held-out OOD nivel 2: 2000
cuádruplas nunca vividas, componentes de las 2304 parejas,
evaluación limpia; held-out nivel 1: 576 parejas. 20 semillas.
Azar 8,3%. Comidas/dolores por 100 encuentros held-out.
Sonda geométrica (solo mide representación, no es vida ni ajusta
nada): 20000 cuádruplas muestreadas con semilla declarada de las
2304 parejas, tras la vida; etiquetas padre/hijo salen de las
tablas elaboradas, no de los valores ocultos (salvo brazo D y la
accuracy de ancla).

## Representación y medida de contención (declaradas)

Primaria (estado interno elaborado, como en dos bloques):
r = [one-hot código_x, código_y, código_u, código_w, one-hot a,
one-hot b] en R72, con códigos descubiertos por
intercambiabilidad y a=red_C(p), b=red_C(q) de la tabla elaborada.
Padre: ĉ = tabla nivel 2 elaborada (a,b)->ĉ. Hijo: (a,b).
Contención centrada: por hijo con ≥20 ítems, V_hijo = top r=4
componentes principales de sus ítems centrados en la media del
hijo; P_padre = proyector sobre top R=16 componentes principales
de los ítems del padre centrados en la media del padre;
contención_hijo = ||P_padre V_hijo||_F^2 / r. Contención del brazo
= media no ponderada sobre hijos, media sobre 20 semillas.
Secundarias (no puerta): fracción de energía total de variación
del hijo capturada por P_padre; contención del centroide del hijo
en el subespacio padre sin centrar (top R); y brazo exploratorio
de embedding SVD: e_s en R16 de la matriz símbolo×(compañero,
resultado) de la vida fase 1 (solo vida), r=[e_x,e_y,e_u,e_w],
misma contención padre/hijo. Se reportan para interpretar, no
mueven el veredicto.

Forma dada vs contenido descubierto (sin trampas): forma dada
declarada —sesgo de intercambiabilidad, forma factorizada en ambos
niveles y ranuras one-hot del estado interno (la geometría medida
es la de esa representación escrita, no una geometría emergente de
entrenamiento)—; contenido descubierto viviendo: códigos (número
no dado) y tablas nivel 1 y nivel 2 por mayoría de la vida. No se
dan leyes, ni Z12 como operación, ni alias, ni valores.

Bytes que viajan: como escalera C, cabecera 16 B + código por
símbolo 48×4 bits + tabla nivel 1 n²×4 bits + tabla nivel 2
12²×4 bits (185 B esperados). La sonda geométrica no viaja: es
instrumento de medida, declarado.

## Brazos de comparación

- C_escalera: candidato, contención primaria + accuracy held-out.
- D_dada: estructura dada (códigos = valores verdaderos, tablas de
  la misma vida); techo de contención con la misma forma.
- plano: ablación de representación, r solo códigos
  [código_x..código_w] en R48, sin ranuras a/b; mismo padre/hijo.
- padre_barajado: control barajado/shuffled de geometría, etiquetas
  de padre permutadas entre hijos (mismos tamaños de grupo);
  contención recalculada.
- subespacio_aleatorio: control aleatorio, P_padre sustituido por
  subespacio ortonormal aleatorio de igual dimensión R=16.
- A_tabla: tabla concreta nivel 2 (base de accuracy).
- constante: control constante, clase mayoritaria vida nivel 2;
  representación constante, contención definida 0.
- revuelto: control revuelto/shuffled de vida, C con clases de
  ambas fases barajadas; accuracy y contención.
- pieza_apagada: = A_tabla cifra a cifra 20/20 en accuracy.

## Puerta (umbral numérico, declarada antes de medir, no se mueve)

POSITIVO si todo, media 20 semillas:
1. C_escalera accuracy held-out OOD nivel 2 >= 90% (ancla: es la
   misma escalera de ayer) y dolores <= 10/100 (secundaria).
2. Contención primaria C >= 0,80.
3. C supera a padre_barajado en >= 0,30 y a subespacio_aleatorio
   en >= 0,30.
4. D_dada contención >= 0,80 (la forma dada sí anida; si ni D
   anida, la medida no certifica esta representación).
5. Bytes que viajan C <= 4096.
6. Controles: constante accuracy <= 25%, revuelto accuracy
   <= 25%, pieza_apagada = A cifra a cifra 20/20.
PARCIAL si C accuracy >= 90%, contención C >= 0,60 y márgenes
sobre ambos controles >= 0,15, pero falla alguna cláusula.
NEGATIVO en otro caso. Veredicto honesto según la puerta literal.

Parada declarada: no se ajustan r=4, R=16, tamaño de sonda,
umbral de agrupación (70%, >=3), representación ni umbrales tras
ver resultados; incidentes se declaran. Riesgos: ranuras one-hot
escritas pueden hacer la contención trivial o imposible por
construcción (se declara y D/plano lo acotan); alias exactos;
forma factorizada dada; contención centrada mide variación, no
subsunción (la segunda medida del paper queda fuera, declarada);
una sola representación primaria.

## Límites declarados de antemano

No demuestra lenguaje ni escala ni ganancia en la cadena, ni
reproduce el paper (transformers entrenados, taxonomías reales).
Demuestra, si cruza, que el estado interno elaborado de la
escalera anida como subespacios en esta medida; si no cruza, que
su geometría es colapso por equivalencia y la contención no la
certifica. Siguiente pieza se propone con puerta, nada encolado.
