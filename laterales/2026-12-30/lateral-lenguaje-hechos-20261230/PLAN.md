# Lateral lenguaje abierto, pieza 3 (2026-12-30)

Antonio el 2026-12-30 04:46 CET: plan para mejorar el
lenguaje abierto, agentes a trabajar en el. Pieza 3:
excepciones + hechos en tabla minima + composicion abierta,
sellado. Lo medido antes: la ley sale en bytes y deduce; el
hecho memorizado no se deduce, solo se copia (TinyLlama/Qwen
2026-12-29); las excepciones vividas se anotan y re-preguntan
(dificultad maxima). Pregunta: basta ley + tabla minima
(solo excepciones vividas y hechos vividos, nada mas) para
componer en abierto hecho+ley a profundidad nunca vivida, y
rechazar el hecho nunca vivido en vez de inventarlo?

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas.
Parada declarada: no se ajustan semillas, ley, tasas ni
umbrales tras ver resultados; veredicto honesto.
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Mundo y brazos (declarado antes)

96 palabras espanolas reales; cada una atada a un codigo
oculto 0..11 permutado por semilla (significado no ayuda,
declarado) y a un hecho arbitrario p(a): otra entidad de las
96, como una capital, sin ley que lo deduzca. Ley de
relacion: R(a,b,z) = (xa + 2*xb + 3*z) mod 12, z en {0,1},
no dicha al aprendiz. Excepciones: 2% de los pares (a,b)
llevan delta fijo propio que rompe la ley en cualquier z;
solo se aprenden si se viven. Vida: sondas de codigo de las
96 palabras, 800 experiencias R de nivel 1, y sondas de
hecho de 72 de las 96 entidades (24 hechos nunca vividos).
Composicion abierta nunca vivida: profundidad 2 =
R(p(a),b,z) (un hecho + ley) y profundidad 3 =
R(p(p(a)),b,z) (dos hechos + ley), con a elegido para que
los hechos de la cadena esten vividos; el par final puede
ser excepcion vivida o no. retenido_ood sellado e identico
entre brazos por semilla: 2000 pares nivel 1 nunca vividos,
re-pregunta de excepciones vividas con z nuevo, re-pregunta
de hechos vividos, hechos nunca vividos (respuesta correcta:
abstenerse/rechazar), 1000 preguntas profundidad 2 y 1000
profundidad 3 nunca vividas.

Brazos: (A) solo ley: descubre coeficientes buscando la
formula que explica mas experiencias vividas, sin tabla;
(B) ley + tabla minima: misma ley, anota solo pares vividos
con residuo no nulo (excepciones) y solo hechos vividos;
ante hecho no anotado se abstiene; (C) tabla completa que
memoriza toda la vida pregunta-respuesta; (D)
control_revuelto: mismos bytes que B con valores de hechos
y deltas de excepcion permutados; constante: clase fija.
controles todos declarados. Presupuesto de bytes a igual
coste: B viaja con codigos 4 bits/palabra (48 B) + ley
(3 B) + tabla de excepciones vividas (3 B/entrada) + tabla
de hechos vividos (mapa de bits 12 B + 1 B/hecho); D mismos
bytes; C declara sus bytes reales. metrica_secundaria: I =
(profundidad3% - control_revuelto profundidad3%)/bytes_B x
1000 y alcance = preguntas deducibles (nivel 1: 96^2 x 2;
profundidad 2 y 3 combinatorias declaradas) / bytes_B;
umbral de metrica secundaria declarado: I y alcance/byte
reportados, sin clausula de cruce propia.
Umbral_numerico en cada clausula de la puerta.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas:
1. ley: brazo B retenido_ood nivel 1 >= 95% (techo ~98%
   por excepciones nunca vividas) y coeficientes exactos
   en >= 80% de semillas.
2. excepciones: re-pregunta sellada de excepciones vividas
   con z nuevo >= 90% en B y <= 20% en A (sin tabla no hay
   excepcion que valga).
3. hechos: re-pregunta de hechos vividos >= 95% en B y
   <= 20% en A; rechazo/abstencion ante hechos nunca
   vividos >= 95% en B.
4. composicion abierta: B profundidad 2 >= 90% y
   profundidad 3 >= 85%, nunca vividas; A profundidad 3
   <= 20% (sin hechos no compone).
5. control_revuelto, tabla completa y constante <= 20% en
   profundidad 3; minimalidad: bytes_B <= bytes_C / 10 y
   entradas de tabla de B solo vividas (excepciones con
   residuo + hechos sondados, ninguna mas).
PARCIAL si cruzan 1, 4 y 5. NEGATIVO en otro caso.
Veredicto honesto (veredicto). Riesgos: codigos atados por
sondas, no desde frases reales (otra pieza del plan);
hecho arbitrario tipo capital, no hecho real con contexto;
ley lineal modular declarada como familia buscada; mundo
cerrado de 96 palabras, no espanol abierto; composicion de
una sola relacion, no gramatica abierta. Siguiente pieza
sin encolar: hechos con contexto y excepciones que cambian
con el tiempo.
