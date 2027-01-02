"""LLM arm of the Harbour -> Rust transpiler (Antonio, 2027-01-02).

An LLM receives a Harbour program and proposes Rust. WSPLang does
not trust the proposal: it is verified by compiling with rustc and
running it; on failure the system returns to the last positive,
the weight-dispatch transpiler in harbour_transpiler.py (retorno y
correccion). The LLM proposes, WSPLang verifies and corrects.
Model: local Qwen2.5-0.5B, greedy decoding, no rule donor.
"""
import os
import re
import subprocess

from harbour_transpiler import transpile

PROMPT = """Translate this Harbour program to a complete standalone \
Rust program. Print only Rust code in a ```rust block. The Rust \
program must print exactly what the Harbour program prints, one \
line per ? statement, values separated by single spaces. Harbour \
arrays are 1-indexed, .T. and .F. print as .T. and .F., and \
"abc" = "ab" is true while "abc" == "ab" is false.

Harbour:
```harbour
{src}```

Rust:
"""


def extract_rust(text):
    m = re.search(r"```(?:rust)?\s*\n(.*?)```", text, re.DOTALL)
    return (m.group(1) if m else text).strip() + "\n"


class LLMTranslator:
    def __init__(self, model_path, max_new_tokens=512):
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens
        self._tok = self._model = None

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.model_path)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_path, dtype=torch.float32)
        return self._tok, self._model

    def translate(self, harbour_src):
        tok, model = self._load()
        prompt = PROMPT.format(src=harbour_src)
        ids = tok(prompt, return_tensors="pt")
        out = model.generate(**ids, max_new_tokens=self.max_new_tokens,
                             do_sample=False,
                             pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0][ids["input_ids"].shape[1]:],
                          skip_special_tokens=True)
        return extract_rust(text)


def compile_and_run(rust_src, workdir, name):
    """Return (compiled, stdout_bytes or None, error_tail)."""
    os.makedirs(workdir, exist_ok=True)
    rs = os.path.join(workdir, name + ".rs")
    exe = os.path.join(workdir, name)
    with open(rs, "w", encoding="utf-8") as fh:
        fh.write(rust_src)
    rustc = os.path.expanduser("~/.cargo/bin/rustc")
    if not os.path.exists(rustc):
        rustc = "rustc"
    c = subprocess.run([rustc, "-O", "-o", exe, rs], check=False,
                       capture_output=True, text=True, timeout=120)
    if c.returncode != 0:
        return False, None, c.stderr[-500:]
    r = subprocess.run([exe], check=False, capture_output=True,
                       timeout=30)
    return True, r.stdout, ""


def hybrid_translate(harbour_src, weights, llm, workdir, name,
                     expected_stdout=None):
    """LLM proposes; WSPLang verifies; fallback is the last positive.

    Verification is compile+run, plus byte-exact stdout when an
    expected output is supplied (sealed evaluation). Returns
    (rust_src, source) with source 'llm' or 'weights'.
    """
    rust = llm.translate(harbour_src)
    compiled, stdout, _err = compile_and_run(rust, workdir, name)
    if compiled and (expected_stdout is None
                     or stdout == expected_stdout):
        return rust, "llm"
    rust, _disp = transpile(harbour_src, weights)
    return rust, "weights"
