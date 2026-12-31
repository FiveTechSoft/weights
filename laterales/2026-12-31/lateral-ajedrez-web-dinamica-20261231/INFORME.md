# Ajedrez self-play en repo y libro web dinámico (2026-12-31)

**POSITIVO, todo con MCP** (`validate_plan` 16/16 antes de
medir, más `server_info`/`round_status` solo lectura;
ronda 187 intacta, nada encolado, sin push, repo intacto).

Fácil: sí a todo. El ejemplo entra en el repo, el libro web
lo incluye como capítulo con página dinámica, se le ve jugar
contra sí mismo en el navegador, y **sí puede modificar sus
pesos de forma dinámica conforme aprende**: tras cada
partida reescribe sus 8 pesos con ridge en fórmula cerrada
sobre sus propias posiciones y resultados, sin gradientes
ni maestro. Las barras de pesos se mueven partida a partida.

## Parche preparado (parche/, espejo de rutas, no aplicado)

- `examples/chess_selfplay.py` (10.893 B, solo stdlib):
  `--quick` en segundos, completo igual al lateral POSITIVO
  de hoy (3×200, sellado 40: 100/75/61,25%).
- `docs/ajedrez_selfplay.md`: capítulo simple→complejo con
  límite honesto.
- `scripts/build_book_site.py`: web-libro actualizado,
  capítulo en sección 5 y página generada
  `docs/libro/ajedrez-dinamico.html` dentro del `--check`
  de sincronía.
- `scripts/ajedrez_dinamico.html`: plantilla nivel online
  **D** (corre en el navegador, sin backend): tablero
  animado, «Jugar y aprender» y «Generación rápida», barras
  de los 8 pesos vivos, generación/partidas/posiciones.

## Verificado (verify.py, results.json)

| Cláusula | Resultado |
|---|---:|
| JS en node, 3 gen × 30 partidas | pesos cambian cada gen (distancia 0,54 / 0,43 / 0,29), tras 1 partida suelta 0,043, 0 ilegales, 3.156 posiciones |
| Sellado JS vs aleatorio (20, semillas 7000) | **100%** |
| Python --quick ×2 | determinista, Q 0,238 > P 0,006, vs aleatorio 100% (vs material 22,5%: con 90 partidas aún es débil, honesto) |
| Libro scratch con parche | 75 páginas, dinámica + capítulo presentes, --check 0 → mutar fuente 1 → regenerar 0, enlaces rotos 0, determinismo byte-idéntico |

Pesos JS finales tras 90 partidas: avance de peón 0,724 el
mayor (coronar gana, como en Python), N 0,292, R 0,276,
Q 0,274, B 0,205, P 0,004. Bytes 16, I citado del lateral
de hoy 1562,5 (no remedido aquí).

## Límite honesto

Parche en scratch sin aplicar: la web pública sigue antigua
hasta aplicar al cierre de la 187 junto al web-libro (la
vigilancia cada 10 minutos avisará a Antonio al verse).
Reglas simplificadas sin enroque/al paso, voraz 1 jugada,
forma de rasgos dada, fuerza de patio. Los pesos dinámicos
son los de la evaluación miniatura, no los de un LLM grande:
la lección es el mecanismo. Siguiente sin encolar: aplicar
al cierre 187 y comprobar online.
