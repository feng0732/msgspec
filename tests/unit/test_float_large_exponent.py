"""Regression tests for parsing large floats near the binary64 maximum.

Before the Eisel-Lemire table was extended past decimal exponent 288, every
number with an exponent in the ~289..308 range was routed to the High
Precision Double fallback, which expands the digit stream into a large
temporary decimal representation and is tens of times slower than the fast
path. These tests lock in bit-exact agreement with Python's ``float`` for
the whole near-maximum class (including long digit strings that go through
the 19-digit truncation check) and the existing "Number out of range" rule
for overflowing inputs across the JSON, MessagePack (lax string) and
``msgspec.convert`` (lax string) entry points.
"""

import struct

import pytest

import msgspec

# The exact integer value of sys.float_info.max (DBL_MAX is an integer
# multiple of 2**971), written as a 309-digit decimal integer.
MAX_EXACT_INTEGER = (
    "1797693134862315708145274237317043567980705675258449965989174768031572"
    "6078002853876058955863276687817154045895351438246423432132688946418276"
    "8467546703537516986049910576551282076245490090389328944075868508455133"
    "9423045832369032229481658085593321233482747978262041447231687381771809"
    "19299881250404026184124858368"
)

# A ~760-significant-digit coefficient form of exactly DBL_MAX.
MAX_LONG_COEFFICIENT = (
    "1.79769313486231570814527423731704356798070567525844996598917476803157"
    "2607800285387605895586327668781715404589535143824642343213268894641827"
    "6846754670353751698604991057655128207624549009038932894407586850845513"
    "3942304583236903222948165808559332123348274797826204144723168738177180"
    "919299881250404026184124858368e308"
)

FINITE_CASES = [
    "1.7976931348623157e308",  # shortest round-trip of DBL_MAX
    "1.7976931348623158e308",  # just above the shortest repr, still max
    "1.797693134862315700000000000000001e308",
    "1e308",
    "1234567890123456789e290",
    MAX_EXACT_INTEGER,
    MAX_LONG_COEFFICIENT,
    "1." + "1234567890" * 70 + "e308",
    "-1.7976931348623157e308",
    "-1e308",
    "-" + MAX_EXACT_INTEGER,
]

OVERFLOW_CASES = [
    "1e309",
    "1.7976931348623159e308",  # past the max/inf rounding midpoint
    "1.8e308",
    "123e308",
    "-123e308",
    "9e308",
]


def _bits(x):
    return struct.unpack(">Q", struct.pack(">d", x))[0]


@pytest.mark.parametrize("s", FINITE_CASES)
def test_large_exponent_json_matches_python_bitwise(s):
    expected = float(s)
    typed = msgspec.json.decode(s.encode(), type=float)
    assert _bits(typed) == _bits(expected)
    # The untyped decoder returns a float for float tokens; for the bare
    # 309-digit integer token it returns the exact arbitrary-precision int.
    untyped = msgspec.json.decode(s.encode())
    if isinstance(untyped, float):
        assert _bits(untyped) == _bits(expected)
    else:
        assert untyped == expected


@pytest.mark.parametrize("s", FINITE_CASES)
def test_large_exponent_msgpack_lax_str_matches_python_bitwise(s):
    data = msgspec.msgpack.encode(s)
    got = msgspec.msgpack.decode(data, type=float, strict=False)
    assert _bits(got) == _bits(float(s))


@pytest.mark.parametrize("s", FINITE_CASES)
def test_large_exponent_convert_lax_matches_python_bitwise(s):
    got = msgspec.convert(s, float, strict=False)
    assert _bits(got) == _bits(float(s))


@pytest.mark.parametrize("s", OVERFLOW_CASES)
def test_large_exponent_overflow_still_raises(s):
    with pytest.raises(msgspec.ValidationError, match="Number out of range"):
        msgspec.json.decode(s.encode())
    with pytest.raises(msgspec.ValidationError, match="Number out of range"):
        msgspec.msgpack.decode(
            msgspec.msgpack.encode(s), type=float, strict=False
        )
    with pytest.raises(msgspec.ValidationError, match="Number out of range"):
        msgspec.convert(s, float, strict=False)


def test_native_msgpack_float64_unaffected():
    # Binary MessagePack floats bypass decimal parsing entirely.
    for x in [1.7976931348623157e308, -1.7976931348623157e308, 1e308]:
        data = msgspec.msgpack.encode(x)
        assert data[0] == 0xCB  # float64 marker
        assert msgspec.msgpack.decode(data) == x
