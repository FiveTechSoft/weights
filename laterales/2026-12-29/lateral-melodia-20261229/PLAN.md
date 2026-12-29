# Lateral melodia clasica MIDI con inteligencia por relaciones (2026-12-29)

Antonio el 2026-12-29 08:23 CET: construye una melodia clasica
(MIDI) con ese nivel de inteligencia. Definicion operativa:
**inteligencia I = (retenido_ood% - control_revuelto%) / bytes
que viajan x 1000**, en retenido_ood sellado nunca oido.
Melodia clasica generada por relaciones, no nota a nota:
motivo semilla, transposicion, inversion, secuencia,
retrogradacion y cadencia; forma periodo antecedente-
consecuente en Do mayor, 32 compases 4/4, piano MIDI.
La receta que viaja son los parametros de las relaciones;
la tabla memorizada guarda cada nota. Brazos: candidato
receta, control_revuelto mismos bytes con parametros
permutados, control constante nota Do, tabla memorizada.
Retorno y correccion: si no cruza, volver al ultimo
positivo, cambiar una cosa con puerta nueva declarada antes
en PLAN-CORRECCION.md; veredicto honesto.

Fuera de la cadena, sin tocar la cadena, ronda 187 intacta,
sin commit ni push, nada encolado, repo weights intacto, sin
tocar roadmap, tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info y
round_status de solo lectura; friccion anotada en INFORME.md
sin modificar el repo. Checkpoint: results.json.
Presupuesto CPU segundos. Presupuesto de bytes a igual coste
dentro de cada brazo: bytes que viajan contados con
codificacion declarada, control revuelto mismos bytes.
Parada declarada: no se ajustan umbrales tras ver resultados;
si no cruza, veredicto honesto negativo o parcial.
metrica_secundaria: dolores por 100 y supervivencia energia
20/+1/-3 sobre retenido final, mas porcentaje de notas en
escala; umbral metrica_secundaria reportado: supervivencia
>= 90% y dolores <= 15/100 y escala >= 95%, sin puerta.

## Construccion y brazos declarados

Motivo de 8 notas en grados de escala con ritmos; frases por
transposicion diatonica, inversion, secuencia descendente,
retrogradacion; cadencias V-I al cerrar periodo; bajo
alberti en mano izquierda generado por acorde. Variaciones
selladas retenido_ood: transposiciones e inversiones del
motivo nunca incluidas en la melodia, 200 preguntas nota a
nota generadas por la misma ley con parametros de la receta.
Candidato deduce con la receta; control_revuelto aplica la
receta con parametros permutados, mismos bytes; constante
predice Do; tabla memorizada solo acierta notas oidas en
posicion oida, bytes = notas x 2. Rechazo fuera de mundo:
grado fuera de escala se rechaza.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada clausula:
1. Candidato >= 95% retenido_ood sellado.
2. control_revuelto <= 30% y constante <= 30%, mismos bytes.
3. I >= 1000 y bytes receta <= 64.
4. Tabla memorizada bytes >= 4x receta y acierto sellado
   <= 30%.
5. MIDI valido: cabecera MThd, >= 200 notas, duracion
   >= 60 s a tempo declarado, rechazo 100%.
PARCIAL si clausulas 1 y 2 cumplen. NEGATIVO en otro caso.
Veredicto honesto (veredicto). Riesgos: inteligencia definida
por nosotros en mundo con ley; la ley musical clasica se da
como gramatica, no se descubre; melodia generada por reglas
declaradas, gusto no medido; extrapolar a LLM real hipotesis.
Siguiente pieza sin encolar: descubrir el motivo desde
ejemplos con sonda sellada.
