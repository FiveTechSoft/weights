"""Read-only Qwen4 PLE address calculation for unpadded, uncached text.

Use the checkpoint's stored multipliers, prime head sizes and offsets.
No attempt to infer seed or edit memory; unsupported metadata fails closed.
"""
from bisect import bisect_right
from itertools import accumulate


def signed64(x):
    return ((x + (1 << 63)) % (1 << 64)) - (1 << 63)


def ngram_rows(tokens, *, vocab_size, eos, multipliers, head_sizes, head_offsets):
    """Return one global row ID per n-gram head at each token.

    Matches signed int64 multiplication/XOR and nonnegative remainder.
    Context is reset after EOS; initial missing tokens are EOS. No cache,
    padding or packed-sequence support.
    """
    if (type(vocab_size) is not int or vocab_size <= 0 or type(eos) is not int
            or not 0 <= eos < vocab_size):
        raise ValueError("invalid vocabulary")
    n = len(multipliers)
    if (n < 2 or not head_sizes or len(head_sizes) != len(head_offsets)
            or len(head_sizes) % (n-1)
            or any(type(m) is not int or not -(1<<63) <= m < (1<<63) for m in multipliers)
            or any(type(s) is not int or s<=0 for s in head_sizes)
            or any(type(o) is not int for o in head_offsets)
            or list(head_offsets) != [0, *list(accumulate(head_sizes))[:-1]]):
        raise ValueError("invalid n-gram head layout")
    per_order = len(head_sizes)//(n-1)
    if not tokens or any(type(t) is not int or not 0<=t<vocab_size for t in tokens):
        raise ValueError("invalid token sequence")
    history = []
    result = []
    for token in tokens:
        context = [token]+list(reversed(history[-(n-1):]))
        context += [eos]*(n-len(context))
        mixed = signed64(context[0]*multipliers[0])
        row = []
        for order in range(2,n+1):
            mixed = signed64(mixed ^ signed64(context[order-1]*multipliers[order-1]))
            start = (order-2)*per_order
            for h in range(start,start+per_order):
                row.append(head_offsets[h]+mixed%head_sizes[h])
        result.append(row)
        if token==eos:
            history.clear()
        else:
            history.append(token)
    return result


class ShardRows:
    """Map numeric-order concatenated row shards to physical rows."""
    def __init__(self, lengths, *, expected_total):
        if (not lengths or any(type(n) is not int or n<=0 for n in lengths)
                or type(expected_total) is not int or sum(lengths)!=expected_total):
            raise ValueError("invalid concatenated shard row count")
        self.ends = tuple(accumulate(lengths))
        self.total = expected_total

    def locate(self,row):
        if type(row) is not int or not 0<=row<self.total:
            raise ValueError("global PLE row out of range")
        shard = bisect_right(self.ends,row)
        return shard,row-(self.ends[shard-1] if shard else 0)
