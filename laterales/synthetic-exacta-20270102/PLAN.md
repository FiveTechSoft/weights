# Synthetic Learner: generación exacta (2027-01-02)

Siguiente tras generación ciega (forma femenina plural 77,3 %,
exacta solo 1,0 %): generar la palabra exacta, no solo la clase.
Sondas exploratorias declaradas antes de esta puerta: códigos
semánticos más finos (dim 16-192, ventana, vocabulario, lambda,
residuo de identidad) fueron negativos honestos para la exacta
(0-1,3 %, rango mediano de la forma verdadera ~250): el código
semántico no lleva la identidad de la raíz. Retorno al último
positivo (leyes género->plural compuestas en blando, decodificación
en vocabulario abierto, raíces selladas de ambas leyes) y una cosa
cambiada: un canal de forma descubierto de la ortografía vivida
(bigramas de caracteres con IDF + SVD, dim 32) junto al canal
semántico (dim 32), peso de forma 4, códigos conjuntos int8 de
64 bytes/palabra, el mismo coste que la generación anterior.
Las leyes se inducen en el espacio conjunto y se guardan int8 en
memoria por ranuras, como antes.

Juicio ciego igual que antes: juez independiente con códigos solo
de frases selladas, brazos anonimizados y mezclados (aprendiz,
identidad, leyes revueltas, frecuencia y solo-semántico como
control del paso anterior), desanonimizado tras puntuar.

Puerta declarada antes de medir (20 semillas, dim 32+32):
- forma exacta del aprendiz >= 80 %
- >= identidad + 50 puntos y >= revuelto + 50 puntos
- >= solo-semántico + 50 puntos
- forma femenina plural >= 90 %
- abstención 100 % en raíces nunca vividas
- retención byte-idéntica de la primera ley 20/20
- determinismo repetido idéntico
- bytes del modelo < 25 % de la tabla de co-ocurrencia
Límite declarado: generar la forma exacta de una raíz vivida no
es hablar libre ni inventar palabras fuera del vocabulario vivido;
la decodificación es el vecino más cercano en vocabulario abierto
de 4.000 palabras. Español técnico de nuestros informes, patrón
morfológico superficial dado como en etapa 6; códigos semánticos y
de forma, pares y leyes descubiertos. Ley en Python; el .wspl
declara y protege. Sin push ni commit: staging verificado para el
agente del chat. Ronda 187 intacta, nada encolado.

## Declaraciones MCP
- Sin tocar cadena: ronda 187 intacta, lateral fuera de cadena,
  sin tocar la ronda en curso; nada encolado; sin push.
- Uso y mejora del MCP: validate_plan, validate_syntax,
  round_status y server_info reales por stdio antes de medir; lo
  que el uso revele se declara y se mejora con tests si aplica.
- Presupuesto de bytes a igual coste: bytes leídos y contados,
  códigos conjuntos int8 dim 64 (64 bytes/palabra) más mapas int8,
  frente a la tabla de co-ocurrencia.
- Riesgos declarados antes de medir: corpus técnico pequeño,
  triples escasos (47), patrón morfológico dado, canal de forma
  puede dominar y convertir la ley en cercanía ortográfica; por
  eso identidad y revuelto llevan el mismo canal de forma.
- Parada declarada si no cruza: veredicto negativo o parcial
  honesto, retorno y corrección con puerta nueva sin mover esta.
- Medida en retenido fuera de distribución: raíces selladas,
  excluidas de ambas leyes; juez solo con frases selladas.
- Control constante o sin-cambio declarado: identidad sin ley y
  frecuencia como controles constantes; revuelto como placebo;
  solo-semántico como control del paso anterior.
- Checkpoint o reanudación declarada: results.json guarda cada
  semilla; la medida se reanuda desde ese checkpoint.
- Umbral de métrica secundaria declarado: forma femenina plural,
  semántica del juez y atestación sellada como métricas
  secundarias; la exacta es la principal.
- Brazos y controles: aprendiz, identidad, revuelto, frecuencia,
  solo-semántico; veredicto positivo solo si cruza la puerta entera.
