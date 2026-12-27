# Laterales 2026-12-27 — preservación

Doce laterales con puerta declarada antes de medir, fuera de la cadena,
sin tocar la ronda 187, el roadmap ni el MCP. Cada carpeta lleva su
PLAN.md, experiment.py, results.json, INFORME.md, MCP-PROPUESTA.md y
validación MCP. Se excluyen `__pycache__/` y los artefactos binarios
`nanowsp.bin` (3.765 B) y `nanowsp2.bin` (4.078 B), regenerables con
sus experiment.py; el conector rechaza binarios.

## Madrugada

1. **lateral-llamacpp-nanowsp — POSITIVO 6/6.** Bloque mínimo con pesos
   escritos por fórmula reproduce el símbolo: held-out 99,81 %,
   dolores 0,19/100, 121 B de descripción. Embedding y MLP cargan el
   símbolo; atención transporta; RoPE/RMS son fontanería.
2. **lateral-dos-bloques-nivel2 — POSITIVO 6/6.** 99,76 % OOD,
   dolores 0,24/100, 201 B que viajan; el orden por fin carga símbolo
   (intercambiar parejas cae a 8,38 %).
3. **lateral-elaboracion-informacion-nueva — NEGATIVO con lección.**
   La posterior de secuencia predice el dolor (82,0 % frente a 48,2 %
   sin orden), pero escribir/olvidar cuentas destruyó la información:
   dolores 9,92 → 15,13 en heredero.
4. **lateral-escalera-borrosidad — PARCIAL.** Nivel 2 OOD 98,2 % y
   97,4 % con contexto observable frente a 30,7/13,0 % sin contexto;
   con ambigüedad invisible colapsa antes que su techo.
5. **lateral-nanowsp-vectores-simbolos — PARCIAL.** Artefacto único
   3.765 B, 4,498 bpb en texto retenido; no cruza la puerta ≤4,20 y
   los vectores dim 4 no pagan (peso 0,0 en la mezcla).

## Mañana («Usa agentes y exploralo»)

6. **lateral-auditoria-antiatajo — PARCIAL 6/7.** El 99,8 % sobrevive
   a posiciones permutadas, alias y escalera; con roles intercambiados
   colapsa a azar (8,33 %): símbolo real, atado al rol.
7. **lateral-subespacios-anidados — NEGATIVO 3/6.** La escalera
   acierta 99,76 % pero su geometría no anida: contención 0,443
   frente a puerta 0,80; el revuelto a azar da 0,810.
8. **lateral-simbolo-cruza-roles — PARCIAL.** La simetría se descubre
   viviendo: confianza 0,903, cruza roles al 98,54 % frente a 99,31 %
   declarada y 8,33 % sin simetría; desconfía en ley asimétrica sin
   envenenar. Falla solo por bytes: 335 frente a 329.
9. **lateral-vectores-que-paguen — PARCIAL 4/5.** Dim 8 SVD-PMI sin
   backprop: artefacto único 4.078 B completo en 4,1275 bpb, cruzando
   la puerta ≤4,20 que la lateral 5 no cruzó. Falla solo la copia
   recortada (peso 0,0). Escribir vectores paga en texto retenido.
10. **lateral-escribir-pesos-coste — PARCIAL 5/6.** Compilar ley
    conocida: 100 % OOD con 24 bits; escribir sin ley: 11,3 %, azar;
    entrenar estándar: 4,1 % OOD. El coste del escritor crece con el
    tamaño de lo desconocido, no con el de la red.
11. **lateral-consecuencia-anticolapso — NEGATIVO 3/7, mecanismo
    confirmado.** Sin regularizador, la consecuencia impidió el
    colapso y creó símbolo (vecino mismo valor 95,3 % frente a 6,4 %);
    falló la puerta OOD (cabeza propia 57,4 %).
12. **lateral-accion-graduada-semilla — NEGATIVO.** Heredero
    80,0 %/9,92 dolores → 75,0 %/11,23. Tercera acción que falla sobre
    la misma información: el cuello no es saber el régimen, es dónde
    actúa ese saber.

Marco de Antonio este día: «En nuestro camino hacia lo simbolico, el
primer paso es generalizar a partir de lo local» y «La observacion y
la repeticion hacen la ciencia». Nada encolado; la cadena elige.

## Tarde (añadidas tras el push de47b7d de las 12 anteriores)

13. **lateral-solucion-mundo-nuevo — POSITIVO 7/7.** El cuello era el
    mundo, no la pieza: con alias y contexto observables, elaboración
    93,9 % OOD, dolores 6,1, supervivencia 100 %, 207 B frente a tabla
    8,1 % y 0 %. Sin estructura en el mundo, 8,5 %: no inventa
    información.
14. **lateral-solucion-herencia-duda — NEGATIVO.** Heredero
    80,0 %/9,92 dolores → 86,7 %/13,22: compra supervivencia cobrando
    dolores y comidas. Cuarta acción que mueve el trueque sin mejorarlo.
15. **lateral-solucion-forma-en-semilla — NEGATIVO 3/7.** Heredero
    46,7 %/22,43 dolores, fresh 13,3 %: elaboración y acción comparten
    posterior y se autoconfirman. Siguiente propuesta sin encolar:
    separar elaboración de acción.
16. **lateral-heakl-novedades-20261227 — revisión.** Sin novedad de los
    autores (arXiv v1, repo faa5fa4); el enlace lleva a la reseña
    alphaXiv. Terceros: en FP32 la atención ordena mal a coordenadas
    grandes; el 100.000×100.000 exige float64 o coordenadas relativas.
    La precisión es parte de la ley que viaja.
17. **lateral-maxforai-20261227 — revisión LastKV.** Chunks viejos
    guardan solo la KV de la última capa y todas leen esa historia
    única (KV 128K en 3B 36,0→3,75 GiB, cifras de autores). Exige
    entrenar; sirve como forma, eco de nuestra escalera.
18. **lateral-rattle-20261227 — revisión.** anthropics/rattle real
    (17 dic, Apache-2.0, research preview no mantenido): contratos
    requires/ensures probados hasta los bytes x86. Como herramienta no;
    como idea, la nuestra formalizada: el contrato viaja con el código
    y lo no probado se declara.
