# Correccion ampliada revision libro (2026-12-31)

Antonio el 2026-12-31: «corrige todo corregible segun
informe revision libro», ampliando P0-P2 a todo lo
corregible verificable. Principal ya medido con la puerta
de PLAN.md, sin moverla: P0 dual exacta en float64
(rel <= 8,7e-11) y predicciones identicas 100/100, pero la
clausula float32 no cruza (rel 0,0129 en M=900 y 0,046 en
M=3000 contra el primal float32, que es el impreciso por
inversion explicita mal condicionada); P1 A=100% B=0%
C=29% D=0%, la revision tenia razon, no hay transferencia
sin reimprimir; P2 retencion primeras 100: 100% a 100,
29/22% a 500, 20/13% a 1000, 13/13% a 10.000 en dos
ordenes, muro de capacidad. Retorno y correccion: volver
al ultimo positivo de cada pieza, cambiar una cosa por
pieza, puerta nueva declarada aqui antes de medir la
correccion, validada con MCP validate_plan kind='lateral'
antes de medir: mcp. Fuera de la cadena, sin_tocar_cadena,
ronda 187 intacta, sin_push, sin commit, nada_encolado,
repo weights intacto (parches preparados en scratch y
verificados sobre copias en scratch, no aplicados al repo
hasta el cierre de la 187), sin tocar roadmap,
tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. Escala comun: **I =
(retenido_ood% - control_revuelto%) / bytes que viajan x
1000**, presupuesto de bytes a igual coste declarado entre
brazos de cada pieza. metrica_secundaria: sensibilidad a
perturbaciones, error maximo por asociacion, tiempo,
retencion por checkpoint; umbral de metrica secundaria en
la puerta. Checkpoint: results-correccion.json y evidencia
MCP en mcp_evidence.json. Presupuesto CPU segundos:
reutiliza claves P2 extraidas, P1 900 pares mixtos, P3 90
personas, determinismo repetido en C1. Parada declarada:
no se ajustan umbrales tras ver la correccion; veredicto
honesto (veredicto). Controles todos declarados en cada
pieza: control_revuelto a igual coste, base sin imprint,
constante.

## C0: dual en float64 interno + parche (una cosa)

Cambio unico: la forma dual calcula en float64 interno y
devuelve delta float32, con solve lineal sin inversion
explicita. Referencia de verdad: delta float64 primal.
Mismos M, semillas, eta y lambda del principal. Ademas
metricas que pedia la revision: error maximo y medio por
asociacion ||delta k - eta v|| con claves reales sudoku,
sensibilidad del acierto sellado A a ruido gaussiano en
delta de norma relativa 1e-3 y 1e-2. Parche preparado en
scratch para engine/nanowsp_runtime.py y
engine/nanowsp2_runtime.py (dual + solve + float64 +
docstring «minimos cuadrados regularizados», no
Moore-Penrose), verificado importando copias parcheadas
en scratch: imprint sudoku 900 pares, acierto sellado A y
delta contra referencia float64. El parche no se aplica
al repo: entra al cierre de la 187 si Antonio lo aprueba,
nada_encolado.

## C1: impresion mixta simbolos y cardinalidades (una cosa)

Cambio unico: la distribucion de los 900 pares, mismo
total y mismos bytes aproximados a igual coste: 300
digitos A, 300 letras a-i B, 300 cardinalidad variable C
(60 por n en {5,6,7,8,10}), eta=5 capa 1 semilla 42.
Selladas: las mismas 100 por familia del principal (nunca
impresas, solape comprobado contra los pares mixtos) y D
mayusculas retenido sin imprimir en ningun brazo.
retenido_ood = media de A, B y C. control_revuelto mixto
con objetivo permutado dentro de su universo, base,
constante. Si C1 no cruza, segunda correccion declarada
entonces: generar pares sinteticos de la regla y subir a
2700, una sola cosa mas.

## C2: reensayo conjunto acumulativo (una cosa)

Cambio unico: en cada checkpoint se re-resuelve
conjuntamente todo lo ya impreso con la forma dual C0
(reensayo), en vez de sumar deltas por lote sin cancelar
la interferencia entre lotes. Mismos datos, ordenes,
eta y lambda del principal P2, claves reutilizadas.
Checkpoints y metricas identicos. La afirmacion a corregir
no es «10.000 sin degradacion» en 8192 parametros, que el
principal ya refuto: es cuanto rescata el reensayo y donde
esta el muro.

## C3: composicion de reglas padre/abuelo (pieza nueva)

Lo corregible verificable de la frontera P3 de la
revision, en miniatura: 30 cadenas disjuntas de 3 personas
de un caracter (90 caracteres imprimibles sin '=', 'P',
'G', 'B'), imprimir relaciones padre «xP=» -> padre y
«padreP=» -> abuelo en las 30, mas ejemplos abuelo «xG=»
en 15 cadenas; sellado abuelo en las otras 15 (relaciones
padre impresas, respuesta abuelo nunca impresa) y
bisabuelo no aplica sin cuarta generacion, se declara.
Un solo delta capa 1 eta=5 como en P1. control_revuelto
de objetivos a igual coste, base, constante. Si no cruza,
composicion en pesos no demostrada en esta miniatura y se
declara tal cual, sin encolar la siguiente.

## C4: auditoria documental verificable (solo lectura)

Comprobar en el repo, sin tocarlo: version pyproject,
version spec WSP-LANG.md, numero de ops, dos servidores
MCP, cifras TinyLlama v3 y vector de conclusion en README
y spec. Salida CORRECCIONES-LIBRO.md con correcciones
exactas para la actualizacion del libro: redaccion
regularizada no Moore-Penrose, titulo Transformer no LLM,
cifras corregidas del vector, fuente unica de verdad de
version. Lo no verificado por nosotros se marca como
reportado por la revision o por el repo, no como medido.

## Puerta de la correccion (antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula:
1. MCP validate_plan de este plan valido antes de medir.
2. C0: dual float64 interno rel contra referencia float64
   <= 5e-3 en float32 para todo M y predicciones selladas
   identicas 100/100; tiempo dual M=3000 < primal float32
   del principal; copias parcheadas en scratch acierto
   sellado A >= 95% y delta rel contra referencia <= 5e-3;
   sensibilidad declarada.
3. C1: A, B y C cada una >= 90% sellado, solape 0,
   controles control_revuelto <= 30% y base <= 30% en la
   media, I y determinismo identico declarados; D se
   declara, no es clausula (alfabeto nunca impreso).
4. C2: reensayo retencion primeras 100 >= 35% a 1000 y
   >= 15% a 10.000 en orden 1, y mejor que el principal
   en ambos checkpoints en ambos ordenes.
5. C3: abuelo sellado >= 80% con controles <= 30%.
6. C4: CORRECCIONES-LIBRO.md con cada afirmacion marcada
   verificada en repo o reportada sin verificar.

PARCIAL si cruzan 1, 2 y 6 y al menos una de 3-5, con los
limites declarados. NEGATIVO en otro caso. Riesgos: C1 con
300 pares por familia puede no bastar en cardinalidad; C2
puede rescatar poco porque el muro es de capacidad, no
solo de interferencia; C3 un solo delta lineal puede no
componer relaciones arbitrarias entre nombres. Siguiente
pieza sin encolar: composicion en dos capas y
entrenamiento sintetico iterativo P4, solo si Antonio las
lanza.
