"""Discover affine Boolean parity and lower it into reserved MLP units of a NanoGPT.

A bit is a signed, position-labelled token. Uniform native attention collects
the bits. Each compiled unit is a GELU hinge on the number of selected ones,
gated by an instruction token. The saved model uses the stock NanoGPT forward.
"""

import json
import math

import torch
from safetensors.torch import save_file

from engine.nanogpt_runtime import GPTConfig, NanoGPT


class ParityLayout:
    def __init__(self, bits, slots):
        if type(bits) is not int or not 2 <= bits <= 10:
            raise ValueError("bits must be 2..10")
        if type(slots) is not int or not 1 <= slots <= 30:
            raise ValueError("slots must be 1..30")
        self.bits, self.slots = bits, slots
        self.width = 2 * (2 * bits + slots + 2)
        self.rows = 4 * (bits + 1)
        self.ff = 1 + (slots + 1) * self.rows
        self.marker = 2 * bits
        self.zero = self.marker + slots + 1
        self.one = self.zero + 1
        self.vocab = self.one + 1
        self.basis = torch.zeros(self.width // 2, self.width)
        for i, row in enumerate(self.basis):
            row[2 * i : 2 * i + 2] = torch.tensor([1.0, -1.0]) / math.sqrt(2)
        self.inputs = self.basis[:bits]
        self.values = self.basis[bits : 2 * bits]
        self.markers = self.basis[2 * bits : 2 * bits + slots + 1]
        self.output = self.basis[-1]
        self.scale = 1 / math.sqrt((bits + 1) / self.width + 1e-5)

    def decode(self, ids, slot):
        if len(ids) != self.bits + 1 or ids[-1] != self.marker + slot:
            raise ValueError("expected all bit tokens followed by the declared opcode")
        if any(type(v) is not int for v in ids) or sorted(t // 2 for t in ids[:-1]) != list(range(self.bits)):
            raise ValueError("expected exactly one token per input bit")
        return sum((t % 2) << (t // 2) for t in ids[:-1])

    @torch.no_grad()
    def install(self, rt, slot, mask, offset):
        if type(slot) is not int or not 0 <= slot <= self.slots:
            raise ValueError("invalid instruction slot")
        layer = rt.model.transformer.h[0].mlp
        start = 1 + slot * self.rows
        reserved = slice(start, start + self.rows)
        if layer.c_fc.weight[reserved].count_nonzero() or layer.c_proj.weight[:, reserved].count_nonzero():
            raise ValueError("instruction already installed")
        selected = [i for i in range(self.bits) if mask & (1 << i)]
        direction = self.values[selected].sum(0)
        barrier = 4 * (self.bits + 1)
        markers = self.markers.sum(0)
        row = start
        for count in range(len(selected) + 1):
            if (count + offset) % 2 == 0:
                continue
            # Four hinges form a trapezoid of height 1/2 at this integer
            # and zero at the other integer counts. Large negative gate
            # arguments suppress all four units on other instruction tokens.
            for shift, sign in ((-0.75, 1), (-0.25, -1), (0.25, -1), (0.75, 1)):
                coef = len(selected) / 2 - count - shift - barrier
                w = 0.5 * direction + coef * markers + barrier * self.markers[slot]
                layer.c_fc.weight[row].add_(40 / self.scale * w)
                layer.c_proj.weight[:, row].add_((12 / 40) * sign * self.output)
                row += 1

    @torch.no_grad()
    def make_base(self, path):
        cfg = GPTConfig(
            block_size=self.bits + 1,
            vocab_size=self.vocab,
            n_layer=1,
            n_head=1,
            n_embd=self.width,
            d_ff=self.ff,
            bias=False,
        )
        rt = NanoGPT(cfg)
        m = rt.model
        for name, param in m.named_parameters():
            param.zero_()
            if ".ln_" in name:
                param.fill_(1.0)
        for i in range(self.bits):
            m.transformer.wte.weight[2 * i].copy_(-self.inputs[i])
            m.transformer.wte.weight[2 * i + 1].copy_(self.inputs[i])
        m.transformer.wte.weight[self.marker : self.zero].copy_(self.markers)
        m.transformer.wte.weight[self.zero].copy_(-self.output)
        m.transformer.wte.weight[self.one].copy_(self.output)
        block = m.transformer.h[0]
        ln1_scale = 1 / math.sqrt(1 / self.width + 1e-5)
        block.attn.c_attn.weight[2 * self.width :].copy_((self.bits + 1) / ln1_scale * self.values.T @ self.inputs)
        block.attn.c_proj.weight.copy_(torch.eye(self.width))
        block.mlp.c_fc.weight[0].copy_(10 / self.scale * self.markers.sum(0))
        block.mlp.c_proj.weight[:, 0].copy_(-0.3 * self.output)
        self.install(rt, self.slots, mask=1, offset=0)  # independent copy-first control
        arch = dict(vocab=self.vocab, d=self.width, heads=1, layers=1, block=self.bits + 1, ff=self.ff, bias=False)
        meta = dict(
            architecture=json.dumps(arch),
            parity_layout=json.dumps({"version": 1, "bits": self.bits, "slots": self.slots}),
        )
        save_file(rt.export_state_dict(), str(path), metadata=meta)


def discover(layout, slot, examples):
    """Row-reduce the observations over GF(2); reject inconsistent or ambiguous laws."""
    basis = {}
    observed = set()
    for row in examples:
        x = layout.decode(row["ids"], slot)
        y = row["target"]
        if x in observed or type(y) is not int or y not in (layout.zero, layout.one):
            raise ValueError("duplicate observation or invalid binary target")
        observed.add(x)
        vector, rhs = (1 << layout.bits) | x, int(y == layout.one)
        while vector:
            pivot = vector.bit_length() - 1
            if pivot not in basis:
                basis[pivot] = (vector, rhs)
                break
            prior, label = basis[pivot]
            vector, rhs = vector ^ prior, rhs ^ label
        if not vector and rhs:
            raise ValueError("observations contradict every affine parity rule")
    if len(basis) != layout.bits + 1:
        raise ValueError("observations do not identify a unique affine parity rule")
    solution = 0
    for pivot, (vector, rhs) in sorted(basis.items()):
        bit = rhs ^ ((solution & vector).bit_count() % 2)
        solution |= bit << pivot
    return solution % (1 << layout.bits), solution >> layout.bits, observed
