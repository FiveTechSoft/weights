# Lateral escalera de inteligencia: aumentar y verificar (2026-12-29)

Antonio el 2026-12-29 07:46 CET: partiendo de un nano LLM
simple, aumenta y aumenta su inteligencia y verifícala.
Definición operativa declarada: **inteligencia
I = (retenido_ood% − control_revuelto%) / bytes que viajan
× 1000**, medida en retenido_ood sellado nunca vivido en cada
escalón. Escalera sobre el mismo nano: tabla → símbolo →
contexto → composición → herencia → adaptabilidad, cada
escalón verificado contra su control y contra el escalón
anterior, y saturación al final. Retorno y corrección: si un
escalón no cruza, volver al último positivo, cambiar una cosa
con puerta nueva declarada antes en PLAN-CORRECCION.md y
repetir sin mover esta puerta.

Fuera de la cadena, sin tocar la cadena, ronda 187 intacta,
sin commit ni push, nada encolado, repo weights intacto, sin
tocar roadmap, tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, más server_info y
round_status de solo lectura; fricción que el uso revele se
anota en INFORME.md sin modificar el repo. Checkpoint:
results.json. Presupuesto CPU segundos a minutos: 10 semillas
y repetición de determinismo. Presupuesto de bytes a igual
coste dentro de cada escalón: bytes que viajan contados con
la codificación declarada, control revuelto con los mismos
bytes. Parada declarada: no se ajustan semillas, vida, ruido,
bytes ni umbrales tras ver resultados; si no cruza, veredicto
honesto negativo o parcial según la puerta.

## Mundo y brazos declarados

Mundo nivel 1 heredado: 48 símbolos (12 valores × 4 alias,
nombres barajados), 4 contextos z=0..3, ley no dada al
artefacto: clase = (v[x] + (1+z)·v[y]) mod 12, ruido 2% en la
vida. Vida base 2400 experiencias, parejas retenido_ood 25%
apartadas antes de vivir, azar 8,33%. Códigos descubiertos por
descenso por coordenadas con 3 reinicios sobre las ecuaciones
vividas, sin backprop y sin saber la respuesta. Nivel 2:
cuádruplas ((x,y,z1),(u,w,z2)), clase2 = (c1 + 2·c2) mod 12
con c1, c2 clases nivel 1; vida de composición 600, cuádruplas
retenido_ood nunca vividas. Control constante: clase de
reserva. Control revuelto por escalón: mismo artefacto con
códigos o tabla permutados, mismos bytes. Rechazo fuera de
mundo: símbolo o contexto fuera de vocabulario se rechaza.
metrica_secundaria: dolores por 100 y supervivencia energía
20/+1/−3 sobre retenido del escalón final; umbral
metrica_secundaria reportado: supervivencia >= 90% y
dolores <= 15/100 se anotan sin puerta.

Escalones, brazo candidato y brazo anterior/control:
0. Tabla memorizada (x,y,z) por mayoría, 4608 B.
1. Símbolo sin contexto: códigos ajustados con forma
   cod[x]+cod[y], 28 B. Anterior: tabla.
2. Símbolo + contexto: forma cod[x]+(1+z)·cod[y], 32 B.
   Anterior: escalón 1.
3. Composición: escalón 2 + tabla de composición
   (c1,c2)→clase2 aprendida con 600 experiencias, 104 B.
   Control sin composición: predecir c1, mismos bytes.
4. Herencia: deriva de nombres, 32 de 48 símbolos
   renombrados por permutación; heredero identifica el código
   de cada nombre nuevo con sonda sellada de auto-parejas
   (s,s,z=0) y (s,s,z=1) repetida 3 veces (288 etiquetas),
   valores y tabla de composición congelados, solo cambia el
   mapa nombre→código, 104 B. Control ciego: mapa viejo sin
   sonda, mismos bytes, tarea nivel 2 tras la deriva.
5. Adaptabilidad: la ley de composición cambia 2→3 tras la
   herencia; candidato elige coeficiente entre {1,2,3,4,5}
   con 24 etiquetas de validación y reescribe solo el peldaño
   de composición, con rollback si la validación empeora,
   104 B. Control sin adaptar: tabla vieja, mismos bytes.
6. Saturación: artefacto final elaborado con el doble de
   bytes (208 B, duplicado) y vida nivel 1 ×4; ganancia
   retenido_ood e I contra el escalón 5.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula, medias de
10 semillas salvo rechazo:
1. Tabla retenido_ood <= 25%; símbolo >= 25% y >= tabla + 15
   puntos; I_símbolo > I_tabla.
2. Contexto >= 90% y >= símbolo + 30 puntos; control
   revuelto <= 25%; constante <= 25%.
3. Composición >= 90%; sin composición <= 25%; control
   revuelto <= 25%; rechazo 100%.
4. Herencia tras deriva >= 90%; ciego <= 40%; control
   revuelto <= 25%.
5. Adaptabilidad >= 90%; sin adaptar <= 25%; coeficiente
   exacto en >= 80% de semillas; control revuelto <= 25%.
6. Saturación: ganancia elaborada sobre escalón 5 <= 2
   puntos y I_elaborada < I_escalón5 (techo: la ley misma).
PARCIAL si cláusulas 1, 2 y 3 cumplen y composición >= 70%.
NEGATIVO en otro caso. Determinismo repetido cifras idénticas
salvo cpu_seconds. Veredicto honesto (veredicto). Riesgos:
inteligencia definida por nosotros para este mundo con ley, no
inteligencia general; cada escalón añade vida o etiquetas
declaradas, no es gratis; forma factorizada dada en escalones
1-2 y familia de composición dada en 3 y 5; alias exactos y
clases discretas; extrapolar a LLM real es hipótesis.
Siguiente pieza sin encolar: meter la escalera en la semilla
larga si la cadena elige, o descubrir la forma sin familia.
