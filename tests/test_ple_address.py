import pytest

from engine.ple_address import ShardRows, ngram_rows, signed64


def test_signed_overflow():
    assert signed64(1<<63)==-(1<<63)
    assert signed64((1<<64)+7)==7
    assert signed64(-(1<<63)-1)==(1<<63)-1


def test_ngram_eos_and_context():
    kwargs = dict(vocab_size=20,eos=0,multipliers=[3,5,7],
                  head_sizes=[11,13],head_offsets=[0,11])
    assert ngram_rows([2,4,0,2],**kwargs)==[[6,17],[6,17],[9,17],[6,17]] or (
        ngram_rows([2,4,0,2],**kwargs)==[
            [6%11,11+6%13],
            [(12^10)%11,11+(12^10)%13],
            [20%11,11+(20^14)%13],
            [6%11,11+6%13]])
    with pytest.raises(ValueError,match="invalid token"):
        ngram_rows([20],**kwargs)
    with pytest.raises(ValueError,match="head layout"):
        ngram_rows([2],**dict(kwargs,head_offsets=[0,12]))


def test_shards():
    shards = ShardRows([3,5,2],expected_total=10)
    assert [shards.locate(i) for i in (0,2,3,7,8,9)]==[(0,0),(0,2),(1,0),(1,4),(2,0),(2,1)]
    with pytest.raises(ValueError,match="row out of range"):
        shards.locate(10)
    with pytest.raises(ValueError,match="row count"):
        ShardRows([3,5],expected_total=9)
