# NanoWSP-3: Table of Stored Key-Value Associations (Linear Associative Memory)

NanoWSP-3 is an experimental architecture with **6 layers and 3.280.128 parameters** (12,51 MB SafeTensors) with synthetic orthogonal base weights, designed as a testbed for linear associative memory through the Gram inversion formula / regularized least squares.

> [!NOTE]
> **Clarification and Scientific Limits:** NanoWSP-3 is not a generalized language model (LLM) nor did it extract weights or activations from MiMo-9B. The 23 associative pairs were defined synthetically to validate that the closed inversion $(K^T K + \lambda I)^{-1} K^T$ in an MLP layer can store 23 associations with 100% retrieval without destructive interference. It does not generalize to questions outside the sample nor does it model natural language syntax.

Below is the battery of the **23 programmed synthetic pairs**, organized into 5 thematic domains, evaluated at 100% exact accuracy with a mean confidence of **98,4%** in **154 ms** of algebraic solving on CPU.

---

## Complete Table of Results by Theme

| # | Theme | Input Prompt | Expected | NanoWSP-3 Prediction | Confidence | Status |
|---|:---|:---|:---:|:---:|:---:|:---:|
| 1 | **Chemistry & Physics** | `SCI: Z79=` | **A** *(Au / Gold)* | **A** | **98.8%** | ✅ PASS |
| 2 | **Chemistry & Physics** | `SCI: Z47=` | **S** *(Ag / Silver)* | **S** | **98.4%** | ✅ PASS |
| 3 | **Chemistry & Physics** | `SCI: Z26=` | **F** *(Fe / Iron)* | **F** | **98.8%** | ✅ PASS |
| 4 | **Chemistry & Physics** | `SCI: H2O=` | **W** *(Water)* | **W** | **99.0%** | ✅ PASS |
| 5 | **Chemistry & Physics** | `SCI: C=` | **L** *(Speed of Light)* | **L** | **99.7%** | ✅ PASS |
| 6 | **Global Geography** | `GEO: ESP=` | **M** *(Madrid)* | **M** | **98.4%** | ✅ PASS |
| 7 | **Global Geography** | `GEO: FRA=` | **P** *(Paris)* | **P** | **95.6%** | ✅ PASS |
| 8 | **Global Geography** | `GEO: JPN=` | **T** *(Tokyo)* | **T** | **97.9%** | ✅ PASS |
| 9 | **Global Geography** | `GEO: BFA=` | **O** *(Ouagadougou)* | **O** | **97.7%** | ✅ PASS |
| 10 | **Global Geography** | `GEO: KAZ=` | **A** *(Astana)* | **A** | **98.4%** | ✅ PASS |
| 11 | **Computing** | `CS: LNX=` | **T** *(Linus Torvalds)* | **T** | **98.7%** | ✅ PASS |
| 12 | **Computing** | `CS: PYT=` | **R** *(Guido van Rossum)* | **R** | **97.4%** | ✅ PASS |
| 13 | **Computing** | `CS: WWW=` | **B** *(Tim Berners-Lee)* | **B** | **99.2%** | ✅ PASS |
| 14 | **Computing** | `CS: LAN=` | **C** *(Dennis Ritchie)* | **C** | **97.0%** | ✅ PASS |
| 15 | **Computing** | `CS: ATT=` | **V** *(Ashish Vaswani)* | **V** | **99.0%** | ✅ PASS |
| 16 | **Humanities** | `LIT: HAM=` | **S** *(Shakespeare)* | **S** | **98.4%** | ✅ PASS |
| 17 | **Humanities** | `LIT: QUI=` | **C** *(Cervantes)* | **C** | **98.5%** | ✅ PASS |
| 18 | **Humanities** | `LIT: HOB=` | **T** *(Tolkien)* | **T** | **98.9%** | ✅ PASS |
| 19 | **Humanities** | `LIT: REP=` | **P** *(Plato)* | **P** | **98.4%** | ✅ PASS |
| 20 | **Agentic & Calculation** | `ACT: 3+4=` | **7** | **7** | **98.9%** | ✅ PASS |
| 21 | **Agentic & Calculation** | `ACT: 9-5=` | **4** | **4** | **98.8%** | ✅ PASS |
| 22 | **Agentic & Calculation** | `ACT: 8/2=` | **4** | **4** | **98.6%** | ✅ PASS |
| 23 | **Agentic & Calculation** | `ACT: 6+2=` | **8** | **8** | **98.2%** | ✅ PASS |

---

## Key Synthesis Metrics

* **Global Accuracy Rate:** **23 / 23 (100.0%)**
* **Cross-Theme Interference:** **0.0%** (Zero destructive distortion)
* **CPU Synthesis Time:** **154.29 ms**
* **Mathematical Operator Used:** Simultaneous inversion of the Gram matrix $(K^T K + \lambda I)^{-1}$ in the 512-dimensional FFN space.
* **SafeTensors Checkpoint:** [`data/nanowsp3_weights.safetensors`](../data/nanowsp3_weights.safetensors)
* **Cryptographic Report:** [`rig_runs/nanowsp3_thematic_benchmark_report.json`](../rig_runs/nanowsp3_thematic_benchmark_report.json)

