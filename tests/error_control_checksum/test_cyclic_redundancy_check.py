import numpy as np

import komm


def test_crc_known_values():
    data = np.unpackbits(np.frombuffer(b"123456789", np.uint8))
    crc16 = komm.CyclicRedundancyCheck(0x11021)  # CRC-16/XMODEM
    assert int("".join(map(str, crc16.checksum(data))), 2) == 0x31C3
    crc8 = komm.CyclicRedundancyCheck(0x107)  # CRC-8
    assert int("".join(map(str, crc8.checksum(data))), 2) == 0xF4
    crc3 = komm.CyclicRedundancyCheck(0b1011)
    word = crc3.append([1, 0, 1, 1, 0])
    assert crc3.num_check_bits == 3 and crc3.check(word)
    word[1] ^= 1
    assert not crc3.check(word)
    odd = np.random.default_rng(6).integers(0, 2, 77)
    assert crc16.check(crc16.append(odd)) and not crc16.check(odd[:10])

