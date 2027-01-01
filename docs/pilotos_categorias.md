# Pilots by category: models that are born and learn

**Technology to improve everyone's life.**

Four dynamic pilots on the book website, one per sector of
Misión Andalucía. It is not a generic local AI: WSPLang generates a
small model for each case, the model lives through episodes and rewrites
its weights with a closed form (ridge), without a gradient step and
without expensive hardware.

| Pilot | Live page | What it learns |
|---|---|---|
| Mobility | `piloto-movilidad.html` | Corridor congestion |
| Port Logistics | `piloto-logistica.html` | Port bottleneck |
| Agrotech | `piloto-agro.html` | Irrigation need |
| Gaming | `piloto-gaming.html` | Adaptive NPC pressure |

Facts (declared simulated data, 240 lived episodes, 120
sealed never-lived, 14-byte model): sealed R² 0,981–0,990
and mean error 0,014–0,016 in the four categories; with the weights
shuffled (same bytes) the R² falls to 0,54 / −0,67 / −1,33 / −0,12.
Reproducible with `python3 examples/pilotos_categorias.py --quick`;
the JS core of each page gives the same figures in node.

Honest limits: simulated data, built linear law and given
features. It does not claim real results from the street, port, greenhouse or
players: that is the real pilot with Misión Andalucía, measured with
the same sealed gate before any automation.

