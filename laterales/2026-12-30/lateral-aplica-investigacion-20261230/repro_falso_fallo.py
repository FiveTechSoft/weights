"""Reproduce el falso fallo con logica propia, sin ejecutar el clon.

Antes: NanoWSP2 devuelve reg_condition; el handler lee
condition_number -> None; el impresor formatea None:.2f y
revienta tras el exito. Despues: fallback + guarda None.
"""
import json

batch_res = {"reg_condition": 12.345, "delta_frobenius": 0.5}

# antes
res_before = {"condition_number": batch_res.get("condition_number")}
try:
    _ = f"  Condition Number: {res_before.get('condition_number'):.2f}"
    crash_before = False
except TypeError:
    crash_before = True

# despues (logica del parche)
cond = batch_res.get("condition_number")
if cond is None:
    cond = batch_res.get("reg_condition", batch_res.get("unreg_condition"))
line = (f"  Condition Number: {cond:.2f}" if cond is not None
        else "  Condition Number: n/a")
res_none = {"condition_number": None}
cond2 = res_none.get("condition_number")
line_none = (f"  Condition Number: {cond2:.2f}" if cond2 is not None
             else "  Condition Number: n/a")

out = {"crash_antes": crash_before, "linea_despues": line,
       "linea_none_despues": line_none,
       "condition_number_despues": cond}
print(json.dumps(out, indent=2))
with open("results_d.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
