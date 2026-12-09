"""FRT-1 donor response measurement, independent of model backend."""
import numpy as np


def measure_donor(evaluate, discovery, gate):
    """evaluate(rows, guided) returns correct-minus-incorrect label margins."""
    def measure(rows, guided):
        values = np.asarray(evaluate(rows, guided), dtype=np.float64)
        if values.shape != (len(rows),) or not np.isfinite(values).all():
            raise ValueError("invalid donor margins")
        return values

    if not discovery or not gate:
        raise ValueError("nonempty cohorts required")
    if set(x for x, _ in discovery) & set(x for x, _ in gate):
        raise ValueError("overlapping donor cohorts")
    normal = measure(gate, False)
    guided = measure(gate, True)
    gain = int(np.sum(guided > 0)) - int(np.sum(normal > 0))
    mean_change = float(np.mean(guided-normal))
    passed = gain * 20 >= len(gate) and mean_change > 0
    report = {"gate_count": len(gate), "base_correct": int(np.sum(normal > 0)),
              "guided_correct": int(np.sum(guided > 0)),
              "mean_margin_change": mean_change, "passed": passed}
    if not passed:
        return None, report
    return measure(discovery, True)-measure(discovery, False), report
