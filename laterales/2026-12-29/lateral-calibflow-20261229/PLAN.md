# Lateral CalibFlow: fusionar especialistas sin olvidar (2026-12-29)

Antonio el 2026-12-29 13:42 CET: «Lanza CalibFlow como
lateral con puerta, todo con MCP», tras la pieza de la otra
Muse: CalibFlow (arXiv:2612.38977, cifras de autores sin
verificar por nosotros) fusiona especialistas sin
entrenamiento mirando prompts sin etiquetar para saber que
entradas dependen de cada especialista, con el modelo base
como ancla de no olvidar lo general y reponderando al
especialista que mas falla en la prueba piloto. Aqui se
prueba el mecanismo en miniatura nano con especialistas y
herencia, a igual bytes, contra promedio de pesos, suma y
correccion minima etiquetada, con el coste de mirar contado
en la misma moneda que las etiquetas.

Definicion operativa: retenido_ood = retencion sellada en
la region general (ley base) y absorcion sellada en las
regiones de especialista (ley de cada especialista);
I = (min(retencion, absorcion)% - control_revuelto%) /
bytes que viajan x 1000. Retorno y correccion: si una
clausula no cruza, volver al ultimo positivo, cambiar una
cosa con puerta nueva declarada antes en
PLAN-CORRECCION.md y repetir sin mover esta puerta.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado: nada encolado a la
cadena; la cadena elige. Repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas,
determinismo repetido. Parada declarada: no se ajustan
semillas, reglas, parametros ni umbrales tras ver
resultados; veredicto honesto. Riesgos declarados abajo.

## Mundo nano (declarado antes)

48 simbolos, 4 contextos, 12 clases: 192 columnas
(simbolo, contexto). Ley base: clase = (2*perm[s] + 3*z)
mod 12, perm permutacion por semilla. Artefacto base W0
12x192 one-hot de la ley. Cuatro especialistas: el
especialista i cambia la ley solo en su bloque de 12
simbolos y su contexto z=i: clase = (5*perm[s] + 3*z + 1)
mod 12 (48 columnas senal en total). Cada delta de
especialista = senal escasa en sus columnas (-1 clase
vieja, +1 clase nueva) + deriva comun de ajuste fino
G ~ N(0, 0.22) en todas las entradas + ruido propio
N(0, 0.10). La deriva comun es el veneno: sumarla cuatro
veces destruye lo general; promediar diluye la senal a un
cuarto y no absorbe.

## Brazos (igual bytes)

Todos los brazos entregan un unico artefacto fusionado
12x192 cuantizado int8 escala 1/32: 2304 bytes que viajan,
identicos en todos los brazos.

- promedio: W0 + media de los cuatro deltas. Coste 0.
- suma: W0 + suma de los cuatro deltas. Coste 0.
- calibflow: (1) dependencia: 768 prompts sin etiquetar
  (parejas simbolo-contexto uniformes) mirados contra base
  y especialistas; puntuacion de dependencia de la columna
  c para el especialista i = maximo cambio absoluto de
  logit en c. (2) ancla base: columna asignada al
  especialista de mayor dependencia solo si el maximo
  supera 0.75; en caso contrario la columna queda
  exactamente como la base (no olvidar lo general).
  (3) reponderacion piloto: 24 prompts etiquetados por
  especialista de su region (96 etiquetas); alfa_i =
  min(1.5, 1 + error_piloto_i); columna asignada =
  W0 + alfa_i * delta_i. Coste total contado: 768 miradas
  + 96 etiquetas = 864 experiencias.
- correccion_etiquetada: 864 prompts etiquetados
  uniformes (mismo coste total que calibflow, todo
  etiquetas); columna observada queda one-hot de su clase
  verdadera (ley especialista en su region, base fuera);
  columna no observada queda base.
- controles: control_revuelto (delta fusionado de
  calibflow con columnas permutadas, mismos bytes),
  constante (siempre clase 0), base sin fusionar.

Sellado: retencion sobre las 144 columnas generales y
absorcion sobre las 48 columnas senal (media por
especialista), etiquetas selladas nunca usadas salvo el
piloto y el brazo etiquetado declarados. metrica_secundaria: rechazo fuera de mundo (simbolo o
contexto invalido rechazado por la interfaz); umbral de
metrica secundaria declarado en la clausula 5 de la puerta. umbral_numerico en cada
clausula de la puerta. Coste de mirar y etiquetas en la
misma moneda: se reporta min(retencion, absorcion) por
1000 experiencias de coste en cada brazo.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas:
1. calibflow retenido_ood (retencion) >= 90% y absorcion
   >= 90%.
2. calibflow absorcion >= promedio absorcion + 30 puntos
   y calibflow retencion >= suma retencion + 30 puntos.
3. calibflow min(retencion, absorcion) >= correccion
   etiquetada min(retencion, absorcion) - 5 puntos, a
   igual coste total e igual bytes.
4. control_revuelto y constante <= 65% en
   min(retencion, absorcion); I > 0.
5. rechazo fuera de mundo >= 95%.
PARCIAL si calibflow cruza la clausula 1 pero no alguna de
2-4. NEGATIVO en otro caso. Determinismo repetido cifras
identicas salvo cpu_seconds. Veredicto honesto (veredicto).
Riesgos: mundo finito de columnas con dependencia exacta
por columna (en un LLM real la dependencia se estima por
capas/parametros y es ruidosa); familia y umbral 0.75
declarados; la deriva comun gaussiana es un modelo del
ajuste fino, no un LLM real; una mirada cuenta un prompt
presentado al sistema de especialistas (evaluar base y
cuatro especialistas por prompt no multiplica el coste
declarado); forma dada, valores por semilla.
