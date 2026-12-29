# Lateral hacia el tamano de C (2026-12-29)

Antonio el 2026-12-29 10:27 CET: «elaboralo» — que falta
para llegar al tamano de C. Escala comun de hoy: **I =
(retenido_ood% - control_revuelto%) / bytes que viajan x
1000**, mas alcance = combinaciones deducibles / bytes.
Referencia C-mini medida hoy: receta 32 bytes, retenido_ood
99.67%, control_revuelto 27.58%, I=2252.8, alcance 600475
programas, 18764.8 combinaciones/byte; nuestro modelo
geometria 16 bytes, 100%, 45.77%, I=3389.4, alcance 16926,
1057.9 combinaciones/byte. Pregunta: al escalar mundo,
vocabulario, gramatica y semantica, que crece, que cuesta
vida y donde rompe, con forma dada contra forma descubierta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas por
celda principal. Parada declarada: no se ajustan semillas,
escalas ni umbrales tras ver resultados; veredicto honesto.
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Mundo y brazos (declarado antes)

Ley: S simbolos/palabras con codigo oculto en Z13, clase =
(codigo[a] + 2*codigo[b] + contexto) mod 13, contexto en
{0,1}. Escalas S = 24, 96, 384, 1536 (vocabulario/mundo);
vida = experiencias por simbolo 0.78, 1.56, 3.12, 6.25.
Aprendiz forma dada: conoce la ley, descubre codigos desde
experiencias por propagacion de ecuaciones; artefacto que
viaja = codigos empaquetados 4 bits/simbolo + receta 6
bytes. Gramatica/semantica: composicion nivel L combina
2^L simbolos; alcance nivel 1 = S^2 x 2 preguntas, y se
reporta alcance/byte e I por escala. Forma descubierta:
candidatas (coef_a, coef_b) en 1..12 x 1..12 (144 formas),
ajuste en vida escasa y eleccion por validacion sellada de
200 experiencias; se mide acierto de forma verdadera y
retenido_ood resultante, coste = candidatas x validacion.
control_revuelto: codigos permutados, mismos bytes.
constante: clase fija. Presupuesto de bytes a igual coste:
revuelto y artefacto declaran los mismos bytes que viajan.
metrica_secundaria: coste de vida total y de busqueda de
forma; umbral de metrica secundaria declarado: se reporta
con valores > 0 para cada escala, sin cruce en la puerta
salvo clausula 4.

Tareas selladas identicas entre brazos por semilla: 2000
preguntas retenido_ood nunca vividas por celda. Umbral_numerico
en cada clausula.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas:
1. forma dada escala: retenido_ood >= 90% en S=1536 con
   vida 3.12/simbolo, y alcance/byte en S=1536 mayor que
   en S=24 (inteligencia extensa crece).
2. donde rompe la vida: retenido_ood <= 60% en S=1536 con
   vida 0.78/simbolo (hambre, no organizacion).
3. control_revuelto y constante <= 20% en S=384 vida 3.12.
4. forma descubierta: con vida 3.12/simbolo en S=96 elige
   la forma verdadera en >= 80% de semillas; con vida
   0.78/simbolo elige la verdadera en <= 50% (descubrir
   forma cuesta vida/busqueda, es el cuello hacia C).
5. tabla que falta hacia C: alcance C-mini 600475 frente
   al nuestro por escala, bytes, vida total y coste de
   busqueda declarados.
PARCIAL si cruzan 1 y 3. NEGATIVO en otro caso. Veredicto
honesto (veredicto). Riesgos: ley ciclica miniatura, forma
de familia dada incluso al descubrir coeficientes, C real
tiene gramatica/semantica abiertas no acotadas; extrapolar
es hipotesis. Siguiente pieza sin encolar: descubrir
gramatica desde programas/frases reales sin dar familia.
