#!/usr/bin/env python3
"""Revision3: audit claims vs fetched remote main + README doc fix.
Recounts everything; writes results.json checkpoint and staged README."""
import difflib, hashlib, json, os, re
here = os.path.dirname(os.path.abspath(__file__))
readme = open(os.path.join(here, "orig/README.md"), encoding="utf-8").read()
wsplang = open(os.path.join(here, "orig/WSPLang.md"), encoding="utf-8").read()
sb = open(os.path.join(here, "orig/docs_state_bridge.md"), encoding="utf-8").read()
rl, wl, sl = readme.splitlines(), wsplang.splitlines(), sb.splitlines()

def ev(lines, needle):
    for i, l in enumerate(lines, 1):
        if needle in l:
            return i
    return None

claims = []
def claim(name, verdict, evidence):
    claims.append({"claim": name, "verdict": verdict, "evidence": evidence})

ops = ["peek","semantic_map","edit_column","edit_neurons","apply_patch",
       "rollback_last","commit_manifest","compile_knowledge","bench_run",
       "bench_compare","bench_table"]
claim("runtime 1.0.0", "true", f"README:{ev(rl,'runtime version 1.0.0')}")
claim("named ops present in README", "true",
      {op: ev(rl, op) for op in ops})
claim("mandatory bench identity hashes", "true",
      f"README:{ev(rl,'mandatory identity: served model sha')}")
claim("State Bridge Qwen 91 vs 89, PPL 31.060 vs 31.210", "true",
      f"state_bridge:{ev(sl,'31.060')} (R2=0.7139 line {ev(sl,'0.7139')})")
claim("State Bridge TinyLlama 51 vs 59", "true",
      f"state_bridge:{ev(sl,'51/100')} (R2=0.4834)")
claim("R2>=0.70 frontier", "partial",
      f"state_bridge:{ev(sl,'R^2 >= 0.70')} stated as requirement from "
      "two points (0.7139 works, 0.4834 fails); doc itself says modest/"
      "not significant vs base at N=100 for Qwen")
claim("donorless skill creation failed (extrapolation, gradient, "
      "jump 0/7, merges, self-distillation=base)", "true",
      f"README:{ev(rl,'Creating a skill without a donor')}")
claim("delta_to_lora transfer works, needs donor", "true",
      f"README:{ev(rl,'It **needs a donor**')}")
claim("NanoWSP/n-gram is lookup table, not language model", "true",
      f"README:{ev(rl,'lookup table, not a synthesized language model')},"
      f"{ev(rl,'not a language model')}")
claim("README 1.0.0 vs WSP-LANG.md 0.8.3 mismatch", "false_outdated",
      f"WSPLang.md:1 '# WSPLang 1.0.0'; 0.8.3 only as changelog entry "
      f"WSPLang.md:{ev(wl,'- 0.8.3')}; file renamed WSP-LANG.md->"
      "WSPLang.md on 2027-01-02 (main 3566623)")
claim("next step: build synthetic_learner_01.wspl", "already_done",
      "programs/synthetic_learner_01.wspl on main (search_code, "
      "12 hits incl. _02/_03); stages 2-4 pushed to main a17ea35 "
      "2027-01-02; reviewer snapshot predates them")
claim("README documents the Synthetic Learner", "false_gap",
      f"'synthetic_learner' occurrences in README: "
      f"{readme.count('synthetic_learner')}; 'Synthetic Learner': "
      f"{readme.count('Synthetic Learner')}")
claim("autonomous synthetic learning / open language not demonstrated",
      "true_with_miniature_update",
      "general donorless skill still not achieved (README donor row); "
      "stages 2-4 demonstrate the full chain only in a synthetic "
      "miniature, law in Python, .wspl declares/guards")

row = ("| **Synthetic Learner, stages 2-4** (2027-01-02, "
       "`programs/synthetic_learner_01.wspl` to `_03.wspl`, "
       "`engine/synthetic_*.py`, reports in `laterales/synthetic-*/`) | "
       "One organism, no dictionary, no rule given, no donor, no "
       "backpropagation: discovers symbols and two context rules from "
       "experiences, composes them on sealed triples never lived "
       "(99.7-100 %, 20 seeds; memorization 0 %, shuffled <= 0.15 %; "
       "artifact 304 B vs 69,604 B of experiences). Stage 3 adds "
       "partial aliases, polysemy, homonyms with honest abstention, "
       "exceptions and a silent law change adapted to (95.8-100 % "
       "recovered). Stage 4 lives three successive worlds and retains "
       "all three at 100 % (20/20 seeds) from the consolidated "
       "artifact, revising only the contradicted world. | "
       "✅ Measured in a synthetic miniature. **Limits:** alias-exact "
       "worlds, designer-given world/context tokens and "
       "interchangeable-in-context bias; the law lives in Python "
       "modules and the `.wspl` declares/guards, writing no weights. "
       "Not open language, not an LLM, and not a general donorless "
       "skill (row above stands). Compiling what was learned into "
       "weights (stage 5) and open language (stage 6) are pending. |\n")

section = """
### Synthetic Learner: learning rules nobody wrote (miniature)

`programs/synthetic_learner_01.wspl` to `_03.wspl` declare the chain
the December symbol experiments pointed at: observe experiences,
discover equivalences and symbols, induce unwritten rules, compose
them on sealed combinations never lived, consolidate memory across
successive worlds and revise only what new evidence contradicts.
Sealed figures and controls are in the status table above; full
reports live in `laterales/synthetic-learner-20270102/`,
`laterales/synthetic-etapa3-20270102/` and
`laterales/synthetic-etapa4-20270102/`. Honest surface: the organism
lives in `engine/synthetic_*.py` (Python); the `.wspl` programs
declare and guard the experiment and write no weights. This is a
synthetic miniature with designer-given world structure, not open
language and not a general skill created without a donor.
"""

anchor_row = "| **MIT Exp 8 replication**"
assert anchor_row in readme and readme.count(anchor_row) == 1
new = readme.replace(anchor_row, row + anchor_row, 1)
anchor_sec = "### nanoGPT W0 declared as data"
assert new.count(anchor_sec) == 1
new = new.replace(anchor_sec, section.strip() + "\n\n" + anchor_sec, 1)

diff = list(difflib.unified_diff(readme.splitlines(), new.splitlines(),
                                 lineterm=""))
removed = [l for l in diff if l.startswith("-") and not l.startswith("---")]
added = [l for l in diff if l.startswith("+") and not l.startswith("+++")]
res = {
  "main_head": "a17ea35",
  "claims": claims,
  "claims_total": len(claims),
  "readme_bytes_before": len(readme.encode()),
  "readme_bytes_after": len(new.encode()),
  "diff_lines_added": len(added),
  "diff_lines_removed": len(removed),
  "synthetic_learner_mentions_after": new.count("synthetic_learner"),
  "limits_stated": all(s in new for s in
      ["Not open language", "writing no weights",
       "not a general donorless", "designer-given"]),
  "positive": len(removed) == 0 and new.count("synthetic_learner") > 0,
}
os.makedirs(os.path.join(here, "staged"), exist_ok=True)
open(os.path.join(here, "staged/README.md"), "w", encoding="utf-8").write(new)
json.dump(res, open(os.path.join(here, "results.json"), "w"),
          indent=2, ensure_ascii=False)
print(json.dumps(res, indent=2, ensure_ascii=False))
