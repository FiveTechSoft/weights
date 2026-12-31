# Rubik web dinámica — informe (2026-12-31)

**POSITIVO tras retorno y corrección, todo con MCP**
(`validate_plan` 17/17 antes de medir en principal y tres
correcciones, más `server_info`/`round_status` de solo
lectura; ronda 187 intacta, nada encolado, sin push).

Fácil: sí resuelve, sí se ve dinámicamente y sí modifica
sus pesos conforme aprende. Gira al azar, vive colores,
tras cada lote de 100 giros reescribe sus pesos
(permutaciones 72 B + heurística 50 B = 122 B que viajan)
y con ese modelo resuelve mezclas nunca vividas.

## Serie honesta (puerta antes de medir, no se mueve)

| Pieza | Cambio | Sellado 40 mezclas 8 giros |
|---|---|---:|
| Principal | beam 32 + heurística 6 rasgos | 17,5% NEGATIVO |
| Corrección 1 | pesos por posición (25) | 2,5% → 25,0% NEGATIVO |
| Corrección 2 | best-first guiado por pesos | gen1 40% → gen4 12,5% NEGATIVO |
| Corrección 3 | solver bidireccional exacto en su modelo | **0% → 100% POSITIVO** |

La heurística lineal sola engaña a la búsqueda; el salto
vino del modelo exacto aprendido + búsqueda exacta en él.

## Corrección 3 (positiva)

- Vida: lotes de 100 giros propios; permutaciones
  identificadas 72/72 ya en el primer lote y exactas
  (`perms_exact` true); pesos heurísticos reescritos por
  lote (0 → −1,4762 el sesgo; simetría: pocos valores
  distintos, declarado).
- Sellado: **40/40 (100%)** mezclas de 8 giros semillas
  9000.. nunca vividas, planificado en su modelo y
  ejecutado en el mundo; gen0 sin vivir 0/40;
  control revuelto mismos 122 B: 0/40; constante 0/40.
- Nodos: 71.646 totales, 1.791 por mezcla resuelta.
  I = (100 − 0)/122 × 1000 = **819,7**. Determinismo
  idéntico al repetir. CPU 6,5 s.
- Ejemplo sellado: mezcla `R2 U2 F' U F' U' F R` →
  plan `U R F2 R F U' F2 R`, 9 estados en la página.

## Página dinámica (parche/, no aplicado)

`parche/scripts/rubik_dinamico.html`: autónoma, sin
dependencias (nivel online D). Red del cubo animada,
botón resolver paso a paso, deslizador de lote con
posiciones identificadas, % sellado y barras de pesos
cambiando. Datos reales de `results.json` embebidos por
`build_page.py`; verificada con node (`verify_page.js`:
9 estados, curva 0→100, layout 24). Capítulo
`parche/docs/rubik_dinamico.md` y ejemplo
`parche/examples/rubik_selfplay.py --quick` ejecutado:
POSITIVO, 40/40, ~6,6 s. Aplicar al repo/libro espera
cierre de la 187, como el resto de parches de hoy.

## Límite honesto

Familia de permutaciones dada, valores descubiertos de su
vida. La búsqueda bidireccional es arnés declarado, no
vive en los pesos: en los pesos vive el modelo del cubo.
Identificación satura en el primer lote (100 giros), así
que la curva salta 0→100 y luego es plana; los pesos
heurísticos siguen cambiando pero no son los que resuelven.
2x2 no es 3x3; no es un LLM general. Siguiente sin
encolar: 3x3 con orientación y lotes más pequeños para
curva gradual.
