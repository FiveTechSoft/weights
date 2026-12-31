# Menú web profesional — POSITIVO, todo con MCP

Antonio 2026-12-31: menú intuitivo a todos los ejemplos,
gran calidad visual, muy profesional y avanzado. MCP real
por stdio antes de medir: `validate_plan` kind='lateral'
17/17 válido (`mcp_validate.json`), más `server_info` y
`round_status` de solo lectura. Fuera de cadena, ronda
187 intacta, nada encolado, sin push, repo intacto.

## Qué hace el parche

Sobre el generador del libro (versión ajedrez dinámico),
`parche/scripts/build_book_site.py` (18.878 B):

- **Menú superior fijo** en toda página: Libro · Ejemplos
  en vivo · Probar online · GitHub, con marca WSP-Lang,
  `aria-current` en la sección activa y skip-link.
- **Hub `en-vivo.html`**: tarjetas grandes a los 6
  ejemplos dinámicos (ajedrez, go, rubik, sudoku, mundo
  3D, calidad mundo 3D), cada una con insignia y frase
  honesta de qué se ve.
- **Portada con héroe**: «Programar los pesos, no
  entrenarlos», botones a ejemplos en vivo y probar
  online, tarjetas y luego el libro capítulo a capítulo.
- **Estilo profesional**: tema claro/oscuro automático
  (`prefers-color-scheme`), tarjetas con sombra y hover,
  responsive (móvil incluido), foco visible, tipografía
  del sistema, pie común.
- **Registro dinámico unificado**: las 6 plantillas son
  fuentes en `scripts/*_dinamico.html` (mapa de origen en
  `parche/README.md`); si una cambia sin regenerar,
  `--check` falla igual que con un capítulo.

## Verificación (copia scratch completa, `verify.py`)

81 páginas (75 del generador + 6 dinámicas), 0,18 s:

| Cláusula | Resultado |
|---|---|
| Menú en páginas generadas | **75/75 (100%)** |
| Hub enlaza ejemplos | **6/6**, máx. **2 clics** desde cualquier página |
| Enlaces internos rotos | **0** |
| `--check` ok → mutar plantilla sellada → regenerar | 0 → **1** → 0 |
| Control revuelto (destinos permutados) | 6 enlaces rotos, falla como debe |
| Determinismo | byte-idéntico 2/2 |
| Viewport/lang/skip/aria/foco/oscuro | 75/75 en cada uno |
| Contraste texto/fondo | claro 15,05 · oscuro 16,52 · botón 5,73/6,27 (≥4,5) |
| Juego comercial de referencia en el parche | **0 menciones** |

Las plantillas dinámicas no cargan JS externo (núcleos
incrustados): ningún `src=` externo que romper.

## Límite honesto

Parche preparado en scratch, **no aplicado**: la web
pública sigue antigua hasta el cierre de la 187, donde
entra junto al parche web-libro y las plantillas hermanas
(mapas en `parche/README.md`). Calidad visual verificada
por estructura/contraste/enlaces, no por captura: nadie
ha mirado aún el render en un navegador real. Sin
workflows tocados; `--check` en CI sigue esperando
permiso. Nada encolado.
