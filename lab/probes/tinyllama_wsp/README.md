# Completed TinyLlama-WSP research snapshot

This experimental archive imports the exact file blobs through T5C from commit `a0498a2a462dc769c2a9a936782b57c8e6152887` without modifying the runtime or active GitHub workflow directory. The eleven YAML recipes under `ci/` are historical copies, not auto-triggered workflows. Their original paths and pinned source are available at [the historical commit](https://github.com/FiveTechSoft/weights/tree/a0498a2a462dc769c2a9a936782b57c8e6152887). Some recipes depend on expiring GitHub Actions artifacts; this source snapshot does not mirror those artifacts or guarantee they remain downloadable. Use the main roadmap section 17.37 for current verdicts; the copied local roadmap describes the historical development sequence. A successful CI job can report a scientific negative. No model or capability is promoted by this import. T5D/PR113 is deliberately excluded while its evaluation is in flight.

| Stage | Run | Scientific outcome |
|---|---:|---|
| T1 | 47083286336 | Donor not admitted |
| T2A | 47137786182 | Donor not admitted |
| T2R | 47180920056 | MiMo admitted |
| T3A | 47219183172 | Trace capture supported |
| T3B | 47223529439 | Numeric bridge rejected |
| T3C | 47230334234 | Counterfactual bridge rejected |
| T3D | 47238862863 | Last-token interface rejected |
| T4A | 47296764887 | Same-model context prefix supported |
| T5A | 47303547867 | Native final-block response correction rejected |
| T5B | 47384760516 | Wording sensitivity supported |
| T5C | 47388587556 | Same-model late attention replay supported |

All runs refer to https://github.com/FiveTechSoft/weights/actions/runs/ followed by the run ID. No direct cross-family native arithmetic capability has been established.
