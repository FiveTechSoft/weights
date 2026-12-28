# Lateral vectores + tres puertas (2026-12-28), puerta declarada antes de medir

Antonio el 2026-12-28 08:00 CET: "intentalo" — unir vectores al
artefacto de tres puertas. Lateral fuera de la cadena,
sin_tocar_cadena, ronda 187 intacta, sin_push, sin commit ni push,
nada_encolado, repo weights intacto, sin tocar
tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real del repo
(engine/wsplang_mcp_server.py) usado por stdio con validate_plan
kind='lateral' antes de medir. Checkpoint: results.json.

## Artefacto único declarado

Mismo mundo alias+contexto de las tres puertas: 48 símbolos
s0..s47, valor oculto Z12, 4 alias por valor, contexto z en {0,1},
clase nivel 1 (v(x)+(1+z)*v(y)) mod 12, nivel 2 (a+2b) mod 12, ley
no dada al artefacto. Padre vida 1200+1200 ruido 5%, 20 semillas
0..19 para métricas e interrogatorio semilla 7. Deriva heredero:
16 símbolos permutan valores (nombres, no ley), sonda 600
(450 asignar / 150 validar), sin sonda de nivel 2 en el heredero.

Vectores escritos sin backprop: embedding dim 8 por símbolo desde
la matriz de intercambiabilidad de la vida del padre (acuerdo de
salida ante pareja/contexto compartidos, como elaborate) vía
descomposición espectral (autovectores top-8 escalados), en la
línea de los vectores dim8 SVD-PMI que pagan (4,1275 bpb en texto).
Lectura lineal cerrada (ridge lambda=1, sin gradiente) sobre
rasgos [ex, ey, ex*ey, z*ey, z*ex*ey, 1] -> clase nivel 1;
vector de probabilidades softmax de nivel 1 -> lectura lineal
cerrada nivel 2 sobre [pa, pb, 1]. Todo cuantizado int8 con
escalas y evaluado des-cuantizado: lo que viaja es lo que se mide.
Herencia: embeddings y lecturas congelados validados antes de
viajar; el heredero solo re-etiqueta qué fila de embedding lleva
cada nombre, puntuando candidatas en la sonda contra la lectura
congelada, con rollback byte-exacto si empeora en validación.
Interrogable con prompts texto como lateral-interrogar-nano;
fuera de su mundo rechaza, no alucina.

retenido_ood nivel 1: parejas nunca vividas x2 contextos.
retenido_ood nivel 2: 2000 cuádruplas nunca vividas por semilla.
Azar 8,3%. Bytes que viajan <= 1536, presupuesto de bytes a igual
coste: bytes leídos/contados del artefacto cuantizado completo. Supervivencia derivada
energía 20/+1/-3, dolores por 100, metrica secundaria.

## Brazos y controles declarados

Candidato vectores+tres puertas; comparador códigos solos
(elaborate+remap+tabla nivel 2, artefacto 256 B semilla 7);
herencia ciega (filas sin re-etiquetar); ablación vectores
apagados (embedding cero); ablación vectores barajados (filas del
heredero permutadas con semilla fija); constante. Si los vectores
son decorativos, barajarlos no debe doler: esa es la prueba.

## Puerta (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula, medias 20
semillas salvo rechazo:
1. Heredero nivel 2 retenido_ood >= 85% y nivel 1 >= 90%.
2. Heredero >= herencia ciega + 20 puntos nivel 2; dolores
   <= 15/100; supervivencia >= 90% sin cobrarla.
3. Vectores pagan: barajados <= 25% y apagados <= 25% nivel 2, y
   candidato >= códigos solos - 5 puntos (unir no pierde lo ganado).
4. Bytes <= 1536; constante <= 25%; rechazo fuera de mundo 100%.
PARCIAL si nivel 2 >= 70% con rechazo 100% y ablación barajada
<= 25%. NEGATIVO en otro caso. Veredicto honesto (veredicto);
parada declarada (parada): no se ajustan semillas, vidas, sonda,
deriva, ruido, dim, lambda ni umbrales tras ver resultados.
Presupuesto CPU segundos. Riesgos: deriva de nombres no de ley,
alias exactos, forma factorizada dada, dim 8 < 12 valores,
vectores como códigos suaves, dos peldaños no son lenguaje,
supervivencia derivada. Siguiente pieza sin encolar: deriva de
la ley y mundo texto con vectores heredados.
