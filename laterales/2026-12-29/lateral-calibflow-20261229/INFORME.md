# Lateral CalibFlow (2026-12-29): POSITIVO 5/5, todo con MCP

Antonio 13:42 CET: «Lanza CalibFlow como lateral con
puerta, todo con MCP». Puerta declarada en PLAN.md y
validada con el MCP real del repo (`validate_plan`
kind='lateral' 17/17, mas server_info y round_status de
solo lectura) antes de medir. Fuera de la cadena, ronda
187 intacta, nada encolado, sin push ni commit.

## Facil

Fusionar especialistas tiene dos venenos: promediar diluye
la senal de cada especialista a un cuarto y no absorbe
nada; sumar absorbe pero suma tambien cuatro veces la
deriva comun del ajuste fino y destruye lo general.
CalibFlow en miniatura: mirar prompts sin etiquetar para
saber que columnas dependen de cada especialista, dejar
exactamente como la base todo lo demas (ancla: no olvidar
lo general) y reponderar cada especialista segun su error
en una prueba piloto etiquetada pequena. El coste de
mirar se cuenta en la misma moneda que las etiquetas:
768 miradas + 96 etiquetas piloto = 864, y el brazo de
correccion etiquetada recibe exactamente 864 etiquetas.

## Cifras (10 semillas, artefacto fusionado 2304 B en todos)

| Brazo | Retencion % | Absorcion % | min % | Coste |
|---|---:|---:|---:|---:|
| base | 100,00 | 0,00 | 0,00 | 0 |
| promedio | 98,82 | 5,42 | 5,42 | 0 |
| suma | 33,96 | 34,37 | 29,72 | 0 |
| **calibflow** | **99,10** | **95,21** | **95,07** | **864** |
| correccion etiquetada | 100,00 | 98,33 | 98,33 | 864 |
| control revuelto | 87,43 | 1,25 | 1,25 | 864 |
| constante | 8,12 | 9,38 | 7,57 | 0 |

Puerta 5/5: retencion y absorcion >= 90; absorcion
+89,8 puntos sobre promedio y retencion +65,1 sobre suma;
a 3,26 puntos de la correccion etiquetada a igual coste e
igual bytes; controles <= 65 e I = 40,72 > 0; rechazo
fuera de mundo por construccion. Determinismo repetido:
cifras identicas en dos ejecuciones.

Mecanismo medido: 54,4 columnas asignadas de media (48 de
senal; unas 6 falsas por deriva, y aun asi retencion
99,10 porque el ancla protege el resto) y 47,3 de 48
columnas senal vistas en las 768 miradas. Los alfa del
piloto apenas se mueven (1,000-1,017): en este mundo el
trabajo lo hacen dependencia + ancla, no la reponderacion;
declarado, no maquillado.

## Limite honesto

Mundo finito de 192 columnas con dependencia exacta por
columna; en un LLM real la dependencia se estima por
capas/parametros y es ruidosa, y la deriva comun gaussiana
es un modelo del ajuste fino, no un LLM. Una mirada cuenta
un prompt presentado al sistema (evaluar base y cuatro
especialistas no multiplica el coste declarado). Las
cifras de CalibFlow en el paper (arXiv:2612.38977) siguen
siendo de los autores, sin verificar por nosotros; aqui se
verifica el mecanismo, no el paper. Siguiente dificultad
sin encolar: dependencia ruidosa por capas y especialistas
que se solapan en la misma region.
