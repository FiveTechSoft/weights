# Segunda revisión externa WSPLang (2027-01-02): verificación, web y organismo completo

**POSITIVO tras retorno y corrección, todo con MCP** (`validate_plan`
16/16 válido antes de medir; `validate_syntax` PASS; ronda 187
intacta, nada encolado, sin push). Símil: el revisor pide dejar de
coleccionar miniaturas sueltas y juntar al niño entero: observar,
descubrir símbolos, aprender dos reglas, componerlas y no olvidar.
Eso se ha hecho en una sola cadena, en miniatura y con su límite.

## Afirmación a afirmación
- **Veredicto central: VERDADERO.** Aún no hay habilidad general
  sintetizada autónomamente sin donante; compilar ≠ aprender.
- **Web 14 demos: FALSO hoy.** Son 13 (paridad retirada el
  2027-01-01 por no intuitiva). Libro de 81 páginas: no verificado
  en el staging vigente; no se afirma.
- **Matriz 66/94 del 8 dic: DESACTUALIZADO.** La matriz vigente es
  del 2026-12-10: 58 PASS / 36 FAIL de 94, 25 por artefactos
  locales ausentes (guardarraíl, no rotura).
- **TinyLlama 76 % vs 49,5 %, JSON 7,5→100 %, TriviaQA externo
  27,5→27,5 %: VERDADERO** cifra a cifra en README.
- **`.wsparch` NanoGPT y MIR-1/WPP: VERDADERO** que existen en el
  repo/web; no se re-verificó su ejecución en este lateral.
- **Corrección de versión del revisor: CORRECTA** (1.0.0; el 0.8.3
  era foto vieja, ya corregido ayer).
- **Jerarquía web: VERDADERO en sustancia.** El panel ya declaraba
  datos simulados, pero la jerarquía visual mezclaba simulación,
  sellado e hipótesis. Corregido abajo.

## Web: jerarquía de evidencia
Leyenda bilingüe al abrir las demos en vivo, tres niveles:
**SIMULADO EN TU NAVEGADOR** (13 ejemplos y panel de 4.096 pesos:
datos simulados declarados, reescritura real, no un LLM aprendiendo
solo), **RESULTADOS SELLADOS** (TinyLlama v3 en modelo real y
barrios en mundos cerrados, límites declarados) e **HIPÓTESIS EN
INVESTIGACIÓN** (aprendizaje sintético autónomo sin donante: aún no
demostrado). Etiqueta igual sobre el panel. Diff contado: solo la
leyenda insertada y la etiqueta; resto byte-idéntico, carrusel 13 y
panel 4.096 intactos. Sin captura en navegador real.

## Organismo sintético completo (una cadena, 5 semillas)
Observa episodios con ruido 5 % e incompletos, descubre
equivalencias, elabora sus símbolos, aprende la regla A (no
escrita), después la regla B (otra, no escrita) heredando códigos,
compone A∘B en triples sellados nunca vividos y retiene A.
Tras tres negativas honestas y retorno y corrección (refinar
códigos con B, vivir B más tiempo, umbral de fusión):
**regla A 91,3–100 % sellado, regla B 93,9–100 %, composición
98,1–100 % en 4.668 triples sellados por semilla, retención de A
tras B 100 %, controles concreta y revuelto 0 %, constante
10,8–32,2 %, 180 bytes frente a 3.594 de los episodios (5,0 %),
códigos descubiertos 9/9 en las 5 semillas.**

Límite sin maquillar: mundo miniatura de alias exactos, sesgo
«intercambiable en contexto = lo mismo» dado, interfaz de
composición declarada (la clase intermedia entra en B como token,
espacio de etiquetas compartido dado), ley en arnés Python y
`.wspl` declara/protege. No es lenguaje abierto ni un LLM, y no
demuestra habilidad general sin donante: demuestra la cadena
completa del revisor en miniatura. Siguiente con puerta, sin
encolar: composición en espacio de códigos propio sin interfaz
dada, y alias parciales/contextuales.

Staging: `push-revision2-20270102/`, SHA-256 verificado, sin
workflows ni `data/nanowsp_key.npz`. Sin push ni commit: lo lanza
el agente del chat.
