# Lateral lenguaje suave (2026-12-30)

Antonio siguiente, objetivo WSP-Lang+MCP 1.0, retorno y
correccion desde integrado real PARCIAL (correccion2:
enmascarada 40,25%, pureza 66,81%, nivel1 37,64%,
profundidad3 38,10%, I=41,1, hechos/excepciones/
abstencion 100%). Una sola cosa cambia: lectura suave
posterior sobre familias desde el codigo decodificado,
sin corte duro al responder la ley. Pregunta: integrar
la incertidumbre de familia de cada palabra recupera la
ley sellada que el grupo duro perdia, contando bytes
enteros? Definicion operativa:
**I = (profundidad3% - control_revuelto profundidad3%)
/ bytes enteros que viajan x 1000**.
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo/parcial, cambiar una cosa con puerta nueva
declarada antes en PLAN-CORRECCION.md y repetir sin mover
esta puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas,
determinismo repetido. Parada declarada: no se ajustan
semillas, corpus, mundo, tasas, brazos ni umbrales tras ver
resultados; veredicto honesto. Riesgos declarados abajo.

## Mundo y motor unico (declarado antes)

Corpus: mismas 945 frases reales en espanol de informes
2026-12-26..29, 80% vida / 20% sellado por semilla,
vocabulario frecuencia >= 8 en vida. Codigo PPMI ventana
+-4 + SVD 16 solo desde vida, comprimido pq4x16 libro
int4 a ~3,09 B/palabra. Verdad oculta declarada: grupo
entre 12 al agrupar codigo real sin comprimir; ley
y = (xa + 2*xb + 2*z + 6*I(xa mod 3 == xb mod 3) +
excepcion) mod 12, excepciones 1,5% de pares. Hecho
arbitrario p(a) sin ley. Vida relacion 800, hechos
vividos 75% vocabulario, resto nunca vivido.

Motor, identico a correccion2 salvo lectura suave:
1. Comprime y decodifica el codigo real.
2. Agrupa lo decodificado en 12 centros; pureza MAP
   contra grupo verdadero como metrica secundaria.
3. Descubre asignacion grupo->valor y coeficientes con
   la vida, primitiva igualdad modulo 3 familia declarada.
4. Anota solo excepcion confirmada con ambos z y mismo
   residuo, y hechos vividos; ante hecho no anotado se
   abstiene (rechazo/abstencion).
5. LECTURA SUAVE (unico cambio): cada palabra viaja como
   posterior sobre las 12 familias,
   p(g|palabra) = softmax(-d2(decodificado, centro_g)
   / (2*tau)), tau = mediana de la distancia cuadratica
   al centro mas cercano, calculada solo del codigo
   decodificado, sin sellado. La respuesta de ley es el
   argmax de la distribucion de y integrando posterior
   de a y de b sobre la ley descubierta. Par anotado en
   tabla de excepciones responde ley dura + excepcion
   (la anotacion manda), como antes.
6. Corriente sellada mezclada en una pasada: enmascarada
   entre 8 candidatas frecuencia parecida en frases reales
   selladas, nivel 1, composicion profundidad 2 y 3 nunca
   vividas, re-pregunta excepciones y hechos vividos,
   hechos nunca vividos (correcto: abstenerse).
   retenido_ood sellado e identico entre brazos por
   semilla: 200 enmascaradas, 1000 por nivel/composicion.

Brazos: (B) motor suave completo alimentado real;
(D) control_revuelto: mismos bytes enteros, filas de
posterior permutadas entre palabras y valores de
hechos/excepciones permutados; frecuencia: candidata o
clase/hecho mas frecuente de la vida; constante: primera
candidata / clase fija 0. controles todos declarados.
Presupuesto de bytes a igual coste, bytes enteros de B:
indices 2 B/palabra + libro 128 + escala 16 + centros
12x16 a 4 bits = 96 + asignacion y ley 16 + tau 1 +
tabla excepciones 3 B/entrada + tabla hechos (mapa 12 B
+ 1 B/hecho); D mismos bytes; frecuencia y constante
declaran los suyos. metrica_secundaria: pureza MAP, masa
posterior en familia verdadera, primitiva exacta, I y
alcance/byte; umbral de metrica secundaria en clausula 1.
Umbral_numerico en cada clausula de la puerta.

## Puerta (declarada antes, no se mueve; misma que integrado real)

POSITIVO si todo, medias de 10 semillas:
1. codigo real comprimido: enmascarada sellada >= 35%,
   pureza de grupo >= 65% y coste efectivo <= 4,5
   B/palabra contando libro y escala.
2. ley en una pasada: B retenido_ood nivel 1 >= 55%.
3. hechos y excepciones: hechos vividos >= 95%,
   excepciones re-preguntadas >= 90%, rechazo/abstencion
   ante hechos nunca vividos >= 95%.
4. composicion abierta: B profundidad 2 >= 50% y
   profundidad 3 >= 45%, nunca vividas.
5. control_revuelto, frecuencia y constante <= 20% en
   profundidad 3 y en enmascarada <= 22%, e I >= 40 con
   bytes enteros.
PARCIAL si cruzan 1, 3 y 5. NEGATIVO en otro caso.
Determinismo repetido cifras identicas salvo cpu_seconds.
Veredicto honesto (veredicto). Riesgos: ley depende del
grupo del codigo real sin comprimir, forma declarada; se
prueba si el codigo real comprimido conserva vecindario
que la ley necesita, no que el espanol abierto tenga esa
ley; corpus pequeno y tecnico; familia ley/primitiva
declarada; hecho tipo capital sin contexto; palabra nueva
sin vida no tiene codigo y se rechaza; tau fijo por
mediana puede ser demasiado frio o caliente.

Sin commit ni push por el agente lateral; nada encolado
a la cadena; la cadena elige.
