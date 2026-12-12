"""Build tiny ICC v2 RGB display profiles in pure Python, so colour-management tests need no
external profile files (and no licensing questions)."""

from __future__ import annotations

import struct

D50 = (0.9642, 1.0, 0.8249)
# sRGB primaries adapted to D50 (the usual matrix of an sRGB ICC v2 profile).
PRIMARIES = {
    b"rXYZ": (0.4361, 0.2225, 0.0139),
    b"gXYZ": (0.3851, 0.7169, 0.0971),
    b"bXYZ": (0.1431, 0.0606, 0.7141),
}


def _s15f16(x: float) -> bytes:
    return struct.pack(">i", int(round(x * 65536)))


def _xyz(x: float, y: float, z: float) -> bytes:
    return b"XYZ " + b"\0" * 4 + _s15f16(x) + _s15f16(y) + _s15f16(z)


def _curve(gamma: float) -> bytes:
    count_and_gamma = struct.pack(">I", 1) + struct.pack(">H", round(gamma * 256))
    return b"curv" + b"\0" * 4 + count_and_gamma + b"\0\0"


def _desc(text: str) -> bytes:
    a = text.encode("ascii") + b"\0"
    return (
        b"desc"
        + b"\0" * 4
        + struct.pack(">I", len(a))
        + a
        + struct.pack(">II", 0, 0)  # Unicode language code and count
        + struct.pack(">HB", 0, 0)  # ScriptCode code and count
        + b"\0" * 67
    )


def _text(text: str) -> bytes:
    return b"text" + b"\0" * 4 + text.encode("ascii") + b"\0"


def make_rgb_profile(gamma: float, name: str) -> bytes:
    """A matrix/TRC display profile with sRGB primaries and a pure power-law tone curve."""
    tags = [
        (b"desc", _desc(name)),
        (b"cprt", _text("No copyright; test profile")),
        (b"wtpt", _xyz(*D50)),
        *((sig, _xyz(*xyz)) for sig, xyz in PRIMARIES.items()),
        (b"rTRC", _curve(gamma)),
        (b"gTRC", _curve(gamma)),
        (b"bTRC", _curve(gamma)),
    ]
    start = 128 + 4 + 12 * len(tags)
    table, data = b"", b""
    for sig, payload in tags:
        while (start + len(data)) % 4:
            data += b"\0"
        table += sig + struct.pack(">II", start + len(data), len(payload))
        data += payload
    body = struct.pack(">I", len(tags)) + table + data
    header = (
        struct.pack(">I", 128 + len(body))
        + b"\0" * 4  # preferred CMM
        + struct.pack(">I", 0x02100000)  # version 2.1
        + b"mntr"
        + b"RGB "
        + b"XYZ "
        + b"\0" * 12  # date
        + b"acsp"
        + b"\0" * 4  # platform
        + struct.pack(">I", 0)  # flags
        + b"\0" * 4  # manufacturer
        + b"\0" * 4  # model
        + b"\0" * 8  # attributes
        + struct.pack(">I", 0)  # rendering intent
        + _s15f16(D50[0])
        + _s15f16(D50[1])
        + _s15f16(D50[2])
        + b"\0" * 4  # creator
        + b"\0" * 16  # profile ID
        + b"\0" * 28  # reserved
    )
    assert len(header) == 128
    return header + body
