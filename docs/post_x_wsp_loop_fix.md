# Proposed Post for X (Twitter / Thread)

**Topic:** Demystifying Weight-Space Programming (MIT Exp 8), Declarative Loop Correction in MiMo-9B with WSPLang and Official Discussion on Hugging Face.

---

### Thread Version (Optimized for X / Twitter)

**Tweet 1 (Hook & Finding):**
Why did editing only 0.016% of the weights of Qwen3.5-0.8B multiply its mathematics score?

It did not inject new formulas or wisdom into it. It excised a pathological self-doubt attractor that was blocking the model.

We have reproduced it empirically step by step, and we have taken it to MiMo-9B 👇🧵

---

**Tweet 2 (The empirical proof in Qwen-0.8B):**
In GSM8K problem #2 ("A robe takes 2 bolts of blue fiber and half that much white fiber..."):
- ❌ **Base Model:** 512 tokens in an indecision loop ("what does half mean? let's re-verify... on the other hand...") until cut off by the token limit (0% accuracy).
- ✅ **Edited Model (MIT Exp 8):** Closes the thought in 80 tokens and concludes: "Blue=2, White=1, Total=3" (+20% delta).

Weight surgery was an unblocking of the output channel, not magic.

---

**Tweet 3 (What happens in MiMo 2.6 Qwen 9B?):**
We checked whether this failure existed in MiMo-9B:
- In mathematics: It does NOT exist. MiMo reasons concisely in 130 tokens and closes the `<think>` cleanly.
- In agents (Tool-Calling): **It DOES exist**. When using tools (`<tool_call>`), MiMo enters identical loops **70% of the time** (invoking the same function with the same arguments over and over again in the face of errors).

---

**Tweet 4 (The declarative solution with WSPLang & Weight Surgery):**
We isolated the singular attractor in Layer 14 (`u_loop_L14.npz`) and applied a rank-1 subtraction in the BF16 weights (`model.language_model.layers.14.mlp.down_proj.weight`).

By modifying only 120.545 weights (0,24% of the layer, 0,0013% of the total model) we disarmed the loop without retraining.

We defined it declaratively in **WSPLang 0.1**:
```wspl
experiment fix_mimo_tool_loops:
    model: MiMo-V2.6-Distill-Qwen-9B
    objective: suppress_agentic_tool_loops
    budgets:
        max_modified_weights = 1271011
        max_delta_norm = 0.04
```

---

**Tweet 5 (Publication on Hugging Face & Open Source):**
We have opened the official thread on Hugging Face with the technical report and the 3 options for applying it (pure PyTorch, WSPLang or Control Vector):

🤗 Discussion on Hugging Face:
https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B/discussions/16

🔗 GitHub Repository (MIT):
https://github.com/FiveTechSoft/weights

🌐 Interactive portal:
https://fivetechsoft.github.io/weights/

CC: @rikiyat @simonw @jarrodwatts @jacsebl @stochi0 @PawelHuryn @javierbits

