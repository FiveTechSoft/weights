# Lateral vectores + tres puertas, intento 2 (2026-12-28)

Intento 1 (PLAN.md, puerta validada MCP 17/17) NEGATIVO medido:
embedding espectral de intercambiabilidad dim8, nivel 1 16,7%,
nivel 2 10,4%, códigos solos 93,0%. No se mueve su puerta ni se
oculta: queda en results.json e INFORME.md. Diagnóstico declarado
antes del intento 2: dim8 espectral genérico trunca los 12
valores; la geometría del vector debe casar con la simetría del
mundo. Observación descubrible sin ley dada: ante pareja/contexto
compartidos, la diferencia de clases entre dos símbolos es
constante; eso define una fase circular relativa por símbolo.

Antonio 2026-12-28 08:00 CET "intentalo". Fuera de la cadena,
sin_tocar_cadena, ronda 187 intacta, sin_push, sin commit ni
push, nada_encolado, repo weights intacto, sin tocar
tests/test_wsplang_model_fails.py ni workflows,
data/nanowsp_key.npz intacto. MCP real validate_plan
kind='lateral' antes de medir el intento 2. Checkpoint:
results2.json.

## Artefacto intento 2 declarado

Mismo mundo, vidas, semillas 0..19, deriva 16 nombres, sonda 600,
retenido_ood nivel 1 parejas nunca vividas y nivel 2 2000
cuádruplas nunca vividas por semilla, azar 8,3%, como PLAN.md.
Embedding dim8 armónico: fase theta por símbolo estimada solo de
diferencias de clase mayoritarias ante contextos compartidos
(rol x cualquier z; rol y z=0), sincronización de fase iterativa
sin backprop; E=[cos k*theta, sin k*theta, k=1..4] cuantizado
int8. Cómputo nivel 1: vector unidad de la primera armónica,
rotación u_x * u_y^(1+z), armónicas de la fase suma, prototipos
de clase por ridge cerrado lambda=1 cuantizado int8. Nivel 2:
vector de probabilidades softmax -> ridge cerrado int8, como
intento 1. Herencia congelada: heredero solo re-etiqueta filas,
rollback si empeora en validación; sin sonda nivel 2.
Interrogable; fuera de mundo rechaza. Bytes que viajan <= 1536,
presupuesto de bytes a igual coste: bytes leídos/contados del
artefacto cuantizado completo. Supervivencia energía 20/+1/-3,
dolores por 100, metrica secundaria.

Brazos: candidato armónico; códigos solos comparador; herencia
ciega; ablación vectores apagados; ablación vectores barajados
(control_revuelto); constante.

## Puerta intento 2 (declarada antes, no se mueve)

POSITIVO si todo, umbral_numerico en cada cláusula, medias 20
semillas salvo rechazo:
1. Heredero nivel 2 retenido_ood >= 85% y nivel 1 >= 90%.
2. Heredero >= herencia ciega + 20 puntos nivel 2; dolores
   <= 15/100; supervivencia >= 90% sin cobrarla.
3. Vectores pagan: barajados <= 25% y apagados <= 25% nivel 2, y
   candidato >= códigos solos - 5 puntos.
4. Bytes <= 1536; constante <= 25%; rechazo fuera de mundo 100%.
PARCIAL si nivel 2 >= 70% con rechazo 100% y barajados <= 25%.
NEGATIVO en otro caso. Veredicto honesto (veredicto); parada
declarada (parada): no se ajustan semillas, vidas, sonda, deriva,
ruido, dim, lambda ni umbrales tras ver resultados del intento 2.
Riesgos: forma circular dada por la observación de diferencias,
primera armónica carga la fase y el resto son potencias, deriva
de nombres no de ley, alias exactos, dos peldaños no son
lenguaje. Siguiente pieza sin encolar: deriva de la ley.
