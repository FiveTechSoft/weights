# Pilotos por categoría en la web — POSITIVO

Antonio, 2026-12-31: webs del repo con piloto real por categoría
(movilidad, logística, agro, gaming), explicado e indicado desde
cada PDF, convencer con hechos. Slogan nuevo aplicado:
«Tecnología para mejorar la vida de todos».

Todo con MCP: `validate_plan` 17/17 antes de medir (evidencia
`mcp_validate.json`), más `server_info`/`round_status` de solo
lectura. Lateral fuera de cadena: ronda 187 intacta, nada
encolado, sin push, repo sin tocar por esta pieza.

## Fácil

Sí: cada categoría tiene ya su página dinámica en el parche de la
web del repo. Entras, mueves los rasgos de hoy (lluvia y obras /
barcos y grúas / temperatura y suelo seco / agresividad y riesgo),
pulsas «Vivir 20 episodios» y el modelo reescribe sus pesos delante
de ti, con las barras moviéndose. No es una IA local genérica: es
generación dinámica de un modelo pequeño para cada caso, que
aprende reescribiendo pesos con fórmula cerrada, sin gradientes ni
hardware costoso.

## Hechos (puerta declarada antes, POSITIVO en las 4)

Datos simulados declarados (ley lineal oculta + ruido en el propio
código), 240 episodios vividos, 120 sellados nunca vividos, modelo
de 7 pesos = 14 bytes:

| Piloto | R² sellado | Error medio | Revuelto (mismos bytes) | I |
|---|---:|---:|---:|---:|
| Movilidad | 0,986 | 0,015 | 0,538 | 32,0 |
| Logística | 0,990 | 0,014 | −0,666 | 118,3 |
| Agro | 0,983 | 0,015 | −1,333 | 165,4 |
| Gaming | 0,981 | 0,016 | −0,115 | 78,3 |

Pesos cero y predecir la media quedan muy por debajo (R² ≤ −0,001
la media; cero muy negativo). JS en node idéntico cifra a cifra al
Python (diferencia 0), determinismo 2/2, páginas sin red (solo
enlace a GitHub), menú del parche con las 4 tarjetas en «Ejemplos
en vivo». Verificación completa en `verify.py` → PUERTA POSITIVO.

## PDF actualizados

Los 4 PDF de Misión Andalucía (movilidad, logística, agro, gaming)
siguen con 10 diapositivas: la página 10 ahora es «Pruébalo tú» con
qué hacer en la página, las cifras selladas, el enlace previsto
`https://fivetechsoft.github.io/weights/libro/piloto-<categoria>.html`
y el slogan nuevo; el slogan antiguo ya no aparece. Render de la
página 10 comprobado visualmente. Originales guardados en
`pdf-antes/` (scratch, no para el repo).

## Límite honesto

- «Piloto real» aquí = mecanismo real y medido con datos simulados
  declarados; todavía no hay datos reales de calle, puerto,
  invernadero ni jugadores. Eso es lo que se pide a Misión, con la
  misma puerta sellada antes de automatizar nada.
- Parche sin aplicar: la web pública sigue antigua hasta el cierre
  de la ronda 187; el PDF lo declara junto al enlace. Vigilancia
  cada 10 minutos sigue activa.
- Ley lineal construida y rasgos dados; valores descubiertos
  viviendo. No afirma resultados del mundo real.

## Parche (parche/, espejo de rutas, no aplicado)

- `scripts/piloto_{movilidad,logistica,agro,gaming}.html`
- `scripts/build_book_site.py` (menú + 4 tarjetas de piloto)
- `docs/pilotos_categorias.md`, `examples/pilotos_categorias.py`
  (`--quick` reproduce las cifras)
