# Límite de inteligencia: cuánto más, ¿hay límite? (2026-12-29)

**POSITIVO 6/6**, todo con MCP (`validate_plan` 17/17 antes de
medir; primera pasada 16/17 por faltar la frase de presupuesto
de bytes, corregida en el PLAN antes de medir), ronda 187
intacta, nada encolado, sin push. Determinismo exacto repetido
salvo cpu_seconds. I = (OOD% − azar 8,33%) / bytes × 1000,
medias de 10 semillas, mundo de la lateral anterior.

## Respuestas medidas

**¿Cuánto más inteligente? Hasta la ley misma, y ahí se acaba.**
El símbolo descubierto (32 B) llegó a **100,0% OOD**, igual que
el dado con los códigos verdaderos (100,0%): I = 2864,6, el
techo de este mundo. Con 3 reinicios del descenso se cerró la
brecha de la lateral anterior (93,65% con un solo arranque).
Ni un byte ni una experiencia más deducen más: no queda nada
no visto por deducir.

**Curva de organización:** código de 2 bits/símbolo (20 B)
13,54% OOD, I=260; 3 bits (26 B) 27,59%, I=741; 4 bits (32 B)
97,43% por mayoría aprendida —100,0% usando la forma—,
I=2784; 8 bits (56 B) 97,43%, ganancia **0 puntos**, I cae a
1591. La inteligencia por byte crece con la organización hasta
que el código dice todo lo que la ley dice; después, elaborar
solo añade bytes y resta I.

**¿Formas más elaboradas, mayor inteligencia? No.**
Elaborada (168 B: códigos 8 bits + composición + duplicado de
fase) 100,0% OOD, I=545,6; simple (32 B) 100,0%, I=2864,6 —
**5,25× más inteligente por byte la simple**. Mismos bytes
barajados: 8,44%, azar. Constante 7,24%.

**Contraejemplo sin ley:** misma forma elaborada sobre clase
aleatoria sin factorización: símbolo **8,42%**, tabla memorizada
4608 B **8,70%** —azar—. Dibujo: receta con ley error 0,0 mm;
misma receta ajustada a puntos aleatorios, error máximo
34,39 mm (medio 14,99). La forma elaborada sin ley detrás no
encierra inteligencia alguna: encierra la ley cuando la hay.

**Descubierto contra dado:** valores descubiertos 100,0% =
dado 100,0%. Forma descubierta entre 9 candidatas: **100,0%
OOD y forma verdadera elegida en 10/10 semillas**, 33 B.
Descubrir no cuesta inteligencia aquí; cuesta vida y búsqueda.

**Saturación de vida:** 300 experiencias ya dan 100,0%; curva
plana hasta 9600 (ganancia 4800→9600 = 0 puntos). En este
mundo el límite se alcanza pronto porque la ley es pequeña
(48 códigos). Rechazo fuera de mundo 100%, dolores 0,
supervivencia 100%.

## El límite, dicho fácil

Sí hay límite, y es doble: **el techo es la ley** —lo que el
comportamiento tiene de regularidad deducible— y **el suelo de
bytes es su descripción** —32 B aquí—. Organizar es acercarse
a ese techo con esos bytes; pasar de ahí es imposible por
definición de deducir: lo aleatorio no se deduce (8,42%) y lo
ya deducido no se deduce dos veces (elaborada = simple).
La organización simbólica sí es la medida, pero solo donde hay
ley: I mide regularidad capturada por byte, no elaboración.
Para un LLM real la extrapolación es hipótesis: reorganizar
pesos puede acercarlo al techo de lo que su conducta tiene de
ley, y puntuarse con I y control barajado; cuánto techo queda
sin capturar en un modelo entrenado no lo mide esta miniatura.

Límites honestos: mundo con ley exacta y alias exactos; forma
buscada dentro de familia de 9; inteligencia definida por
nosotros. Siguiente sin encolar: forma fuera de familia, o I
sobre artefacto real con sonda de conducta.

Informe: PLAN.md · experiment.py · results.json ·
mcp_validate.json (evidencia MCP).
