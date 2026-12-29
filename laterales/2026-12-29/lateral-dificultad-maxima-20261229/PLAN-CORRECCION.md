# Correccion dificultad maxima (2026-12-29)

Retorno y correccion tras principal NEGATIVO honesto
(results-principal.json): clausulas 1 y 5 cruzaron; 2, 3 y
4 no. Causa medida: el criterio de parada del inventor
(SSE <= 0,2% de la varianza total) paraba en 3 rasgos en L2
porque el termino xb^2*z domina la varianza y el residuo de
omitir I(xa>xb) parecia pequeno en relativo, aunque la
forma era falsa (equivalencia 40%, excepciones anotadas
330 de media: estaba anotando su propio error como
excepcion). Ademas un defecto de medicion mio: la exactitud
comparaba arrays (2000,1) contra (2000,) y difundia a
(2000,2000); la composicion, medida aparte, ya daba
97,15/94,86 en L1 con forma equivalente 10/10.

Una sola cosa cambia, declarada antes de repetir: el
inventor para por exactos en la vida, no por SSE relativo:
se acepta el tamano de subconjunto cuando >= 98% de la vida
es exacta tras redondeo (las excepciones son 1,5%, techo
98,5%); si ningun tamano llega, se queda el de mas exactos.
Y se corrige el defecto de difusion en la exactitud
(aplanar predicciones), sin tocar leyes, semillas, gramatica,
brazos, controles, bytes ni umbrales. Misma puerta de
PLAN.md, sin moverla: POSITIVO si todo, medias de 10
semillas en L1 y L2: 1. catalogo retenido_ood <= 70%;
2. inventor >= 95% y forma equivalente >= 80% semillas;
3. excepciones re-preguntadas >= 90%; 4. composicion
profundidad 2 >= 95% y 3 >= 90%; 5. control_revuelto,
tabla y constante <= 20%, I y alcance/byte declarados.
PARCIAL si cruzan 2 y 5. NEGATIVO en otro caso. Veredicto
honesto (veredicto).

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit ni push por el agente lateral,
nada_encolado, repo intacto, data/nanowsp_key.npz intacto.
Presupuesto de bytes a igual coste: el de PLAN.md. MCP real validate_plan kind='lateral' antes de
repetir: mcp. Checkpoint: results.json (principal guardado
en results-principal.json). Presupuesto CPU segundos: 10
semillas por escenario. Parada declarada: no se ajusta nada
tras ver la correccion. Riesgos: los de PLAN.md; primitivas
declaradas, codigos por sondas, significado permutado.
metrica_secundaria: I y alcance/byte como en PLAN.md;
umbral de metrica secundaria declarado: reportarlos por
escenario.
Umbral_numerico en cada clausula. Siguiente pieza sin
encolar: primitivas descubiertas y codigos desde frases.
