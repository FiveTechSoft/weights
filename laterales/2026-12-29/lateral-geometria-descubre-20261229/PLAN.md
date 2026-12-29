# Lateral geometria descubre familia (2026-12-29)

Antonio el 2026-12-29 10:29 CET: «usa geometria» para
descubrir la familia de la ley, muro medido hacia C: fuera
de la familia buscada se deduce azar (8,88%) y ampliarla
rescata (93,71%) pagando busqueda. Pregunta: puede la
geometria proponer familias de relaciones, que el sellado
elija, y rescatar una ley fuera de la familia inicial con
menor coste de busqueda que enumerar a ciegas.

Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada_encolado, repo weights intacto,
sin tocar roadmap, tests/test_wsplang_model_fails.py ni
workflows, data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con
validate_plan kind='lateral' antes de medir, mas server_info
y round_status de solo lectura: mcp. Checkpoint:
results.json. Presupuesto CPU segundos: 10 semillas por
escenario. Parada declarada: no se ajustan semillas,
familias ni umbrales tras ver resultados; veredicto honesto.
Retorno y correccion: si una clausula no cruza, volver al
ultimo positivo, cambiar una cosa con puerta nueva declarada
antes en PLAN-CORRECCION.md y repetir sin mover esta puerta.

## Mundo y brazos (declarado antes)

139 nodos de la geometria compleja de hoy: centro + 6
anillos x 24 angulos, hueco sur; cada nodo con codigo
oculto en Z13, anillo r en 0..6 y angulo t en 0..23.
Experiencia: par (a,b) + contexto z en {0,1} -> clase en
Z13. Leyes verdaderas por escenario, no dichas al aprendiz:
L1 lineal xa+2xb+z; L2 interaccion xa+2xb+3*xa*xb+z;
L3 radial xa+2xb+2*r_a+z; L4 estrella xa+2xb+
5*((t_b-t_a) mod 24)+z; L5 espejo xa+2xb+3*((24-t_a)
mod 24)+z, todo mod 13. Vida: 600 experiencias para
atar codigos con familia elegida; validacion sellada 200
para elegir familia; retenido_ood 2000 preguntas nunca
vividas, identicas entre brazos por semilla.

Familias candidatas que la geometria propone, en orden
geometrico declarado: F0 lineal; F1 +producto; F2 +anillo;
F3 +estrella; F4 +espejo; F5 +giro (desplazamiento angular
exacto k en 1..23); F6 +hueco/contexto extra. Cada familia
ajusta coeficientes por busqueda declarada y se puntua en
validacion sellada; gana la mejor, empate a la mas simple.
Brazos: (A) familia inicial solo F0; (B) geometria propone
F0..F6 en orden y para al primer sellado >=95% (coste =
candidatas evaluadas x validacion); (C) enumeracion ciega
del mismo catalogo en orden barajado por semilla, mismo
presupuesto y parada; (D) control_revuelto: codigos
permutados, mismos bytes; constante: clase fija.
Presupuesto de bytes a igual coste: artefacto que viaja =
codigos 4 bits/nodo + receta familia 8 bytes, igual en A/B/C
y en control_revuelto. metrica_secundaria: coste de
busqueda (candidatas x validacion) y alcance = 139^2x2
preguntas / bytes; umbral de metrica secundaria declarado:
coste B menor que C en media en escenarios fuera de F0.
Umbral_numerico en cada clausula de la puerta.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, medias de 10 semillas:
1. fuera de familia inicial: en L2..L5 brazo A retenido_ood
   <= 30% (el muro) y brazo B >= 90% (geometria rescata).
2. dentro de familia: en L1 brazo B >= 90% y elige F0 en
   >= 80% de semillas (no inventa complejidad).
3. coste: coste de busqueda B <= 60% del coste C en
   L2..L5 (proponer por geometria ahorra frente a ciegas).
4. control_revuelto y constante <= 20% en L2.
5. I = (retenido_ood% - control_revuelto%)/bytes x 1000 y
   alcance/byte declarados por escenario y brazo.
PARCIAL si cruzan 1 y 4. NEGATIVO en otro caso. Veredicto
honesto (veredicto). Riesgos: familias y leyes miniatura
declaradas por nosotros, geometria propone pero el catalogo
sigue dado; C real abierto no demostrado. Siguiente pieza
sin encolar: geometria que proponga familias no catalogadas
desde residuos sellados.
