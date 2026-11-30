"""Native Fourier compilation of a finite affine modular operation.

For ideal arithmetic SiLU(t)-SiLU(-t)=t. Two existing SwiGLU
units therefore implement (x@a)(x@b)*d without a runtime helper.
No training or model inference occurs in this algebraic compiler.
"""
import math

import torch


def features(operands, modulus, law):
    """Domain indicator plus real Fourier factors for two operands."""
    if type(modulus) is not int or modulus < 3 or modulus % 2 == 0:
        raise ValueError("expected odd modulus >=3")
    if len(law) != 3 or any(type(v) is not int for v in law):
        raise ValueError("invalid affine law")
    if operands.ndim != 2 or operands.shape[1] != 2 or operands.dtype != torch.long:
        raise ValueError("expected integer operand pairs")
    if not ((operands >= 0) & (operands < modulus)).all():
        raise ValueError("operand outside modulus")
    a,b=operands.double().T
    values=[torch.ones_like(a)]
    for k in range(1,(modulus+1)//2):
        u=(2*math.pi*k/modulus)*(law[0]*a+law[2])
        v=(2*math.pi*k/modulus)*law[1]*b
        values.extend((u.cos(),u.sin(),v.cos(),v.sin()))
    return torch.stack(values,dim=1)


def compile_fourier(readouts, directions):
    """Map fitted Fourier factors to ordinary gate/up/down projection weights.

    readouts: (1+2*(m-1), hidden), directions: (m, hidden).
    The first feature estimates domain membership; all other features must
    approach zero on unrelated inputs. Each product uses two native units.
    """
    if directions.ndim != 2 or directions.shape[0]<3 or directions.shape[0]%2==0:
        raise ValueError("expected odd number of output directions")
    m,d=directions.shape
    if not d or readouts.shape!=(1+2*(m-1),d):
        raise ValueError("incorrect Fourier readout dimensions")
    if (not readouts.is_floating_point() or readouts.dtype!=directions.dtype
            or readouts.device!=directions.device or not torch.isfinite(readouts).all()
            or not torch.isfinite(directions).all()):
        raise ValueError("finite matching floating-point tensors required")
    g,u,o=[],[],[]
    def product(a,b,c):
        g.extend((a,-a))
        u.extend((b,b))
        o.extend((c,-c))
    product(readouts[0],readouts[0],directions.mean(0))
    y=torch.arange(m,dtype=readouts.dtype,device=readouts.device)
    for k in range(1,(m+1)//2):
        theta=(2*math.pi*k/m)*y
        cosine=(2/m)*(theta.cos()@directions)
        sine=(2/m)*(theta.sin()@directions)
        a,b,c,d=readouts[1+4*(k-1):1+4*k]
        product(a,c,cosine)
        product(b,d,-cosine)
        product(b,c,sine)
        product(a,d,sine)
    return torch.stack(g),torch.stack(u),torch.stack(o,dim=1)
