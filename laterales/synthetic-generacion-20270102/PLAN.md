# Synthetic Learner: generación con juicio ciego (2027-01-02)

Siguiente tras etapa 6 (barrio 4): generar, no elegir entre 8.
Sondas exploratorias declaradas antes de esta puerta: la
continuación libre palabra a palabra en espacio de códigos fue
negativa honesta (el control revuelto igualaba o superaba al
aprendiz en exactitud y en juez de bigramas sellados; la
reordenación por bigramas vividos dominaba y era memorización).
Retorno y corrección al último positivo: las leyes de relación de
la etapa 6. La generación oficial es componer género→plural en
blando y decodificar en vocabulario abierto (4.000 palabras, sin
candidatas dadas): raíz masculina singular nunca vivida en ninguna
de las dos leyes -> forma femenina plural generada.

Juicio ciego: un juez independiente, con códigos descubiertos solo
de las frases selladas (que el aprendiz nunca vivió), recibe las
formas generadas anonimizadas y mezcladas, sin etiqueta de brazo,
y puntúa forma femenina plural, similitud semántica con la forma
verdadera en su propio espacio y atestación en el vocabulario
sellado. Solo después se desanonimiza. Brazos: aprendiz, identidad
(sin ley), leyes revueltas y frecuencia.

Puerta declarada antes de medir (20 semillas, códigos dim 64):
- forma femenina plural del aprendiz >= 65 %
- >= identidad + 40 puntos y >= revuelto + 25 puntos
- similitud semántica del juez >= revuelto + 0,05
- abstención 100 % en raíces nunca vividas
- retención byte-idéntica de la primera ley 20/20
- determinismo repetido idéntico
Límite declarado: generar una forma con concordancia no es hablar
libre; la continuación libre quedó negativa en sonda. Patrón
morfológico superficial dado como en etapa 6; códigos, pares y
leyes descubiertos. Ley en Python; el .wspl declara y protege.
Sin push ni commit: staging verificado para el agente del chat.
Ronda 187 intacta, nada encolado.

## Declaraciones MCP
- Sin tocar cadena: ronda 187 intacta, lateral fuera de cadena,
  sin tocar la ronda en curso; nada encolado; sin push.
- Uso y mejora del MCP: validate_plan, validate_syntax,
  round_status y server_info reales por stdio antes de medir; lo
  que el uso revele se declara y se mejora con tests si aplica.
- Presupuesto de bytes a igual coste: bytes leídos y contados,
  códigos int8 dim 64 (64 bytes/palabra) más mapas int8, frente a
  la tabla de co-ocurrencia.
- Riesgos declarados antes de medir: corpus técnico pequeño,
  triples escasos (47), patrón morfológico dado, generación de
  forma no es habla libre.
- Parada declarada si no cruza: veredicto negativo o parcial
  honesto, retorno y corrección con puerta nueva sin mover esta.
- Medida en retenido fuera de distribución: raíces selladas,
  excluidas de ambas leyes; juez solo con frases selladas.
- Control constante o sin-cambio declarado: identidad sin ley y
  frecuencia como controles constantes; revuelto como placebo.
- Checkpoint o reanudación declarada: results.json guarda cada
  semilla; la medida se reanuda desde ese checkpoint.
- Umbral de métrica secundaria declarado: exactitud abierta y
  atestación sellada como métrica secundaria, sin puerta.
- Brazos y controles: aprendiz, identidad, revuelto, frecuencia;
  veredicto positivo solo si cruza la puerta entera.
