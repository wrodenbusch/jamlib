import numpy as np
import numpy.typing as npt

from .._algebra.BinaryPolynomial import BinaryPolynomial
from ..types import Array1D


class CyclicRedundancyCheck:
    r"""
    Cyclic redundancy check (CRC). It is an error-detecting code in which a message polynomial $u(X)$ of any degree is extended with $m$ *check bits*, the coefficients of
    $$
        c(X) = X^m u(X) \bmod g(X),
    $$
    where $g(X)$ is the *generator polynomial*, of degree $m$. The transmitted word $X^m u(X) + c(X)$ is then a multiple of $g(X)$, and the receiver accepts a word if and only if its remainder modulo $g(X)$ is zero. This is the plain polynomial form: there is no initial register value, no bit reflection and no final XOR. Bits are ordered with the highest-degree coefficient first.

    Parameters:
        generator_polynomial: The generator polynomial $g(X)$, specified either as a [binary polynomial](/ref/BinaryPolynomial) or as an integer to be converted to the former. Its degree $m \geq 1$ is the number of check bits.

    Examples:
        >>> crc = komm.CyclicRedundancyCheck(generator_polynomial=0b1011)
        >>> crc.num_check_bits
        3
        >>> crc.checksum([1, 1, 0, 1])
        array([0, 0, 1])
        >>> crc.append([1, 1, 0, 1])
        array([1, 1, 0, 1, 0, 0, 1])
        >>> crc.check([1, 1, 0, 1, 0, 0, 1])
        True
        >>> crc.check([1, 1, 0, 1, 0, 1, 1])
        False
    """

    def __init__(self, generator_polynomial: BinaryPolynomial | int) -> None:
        self.generator_polynomial = BinaryPolynomial(generator_polynomial)
        if self.generator_polynomial.degree < 1:
            raise ValueError("'generator_polynomial' must have degree at least 1")

    def __repr__(self) -> str:
        args = f"generator_polynomial={self.generator_polynomial}"
        return f"{self.__class__.__name__}({args})"

    @property
    def num_check_bits(self) -> int:
        r"""
        The number of check bits $m$, equal to the degree of the generator polynomial.
        """
        return self.generator_polynomial.degree

    def _shifted_remainder(self, bits: npt.ArrayLike) -> int:
        # Remainder of X^m u(X) modulo g(X), as an integer whose bit i is the coefficient of X^i.
        m = self.num_check_bits
        g = int(self.generator_polynomial)
        mask = (1 << m) - 1
        b = np.asarray(bits, dtype=np.uint8).ravel() & 1
        reg = 0
        if m < 8:  # bit-serial division
            for bit in b.tolist():
                top = ((reg >> (m - 1)) & 1) ^ bit
                reg = (reg << 1) & mask
                if top:
                    reg ^= g & mask
            return reg
        table: list[int] = []
        for byte in range(256):  # (byte * X^m) mod g
            r = byte << (m - 8)
            for _ in range(8):
                r = ((r << 1) ^ g) if (r >> (m - 1)) & 1 else (r << 1)
            table.append(r & mask)
        pad = (-len(b)) % 8  # leading zeros do not change the polynomial
        data = np.packbits(np.concatenate([np.zeros(pad, np.uint8), b])).tolist()
        for byte in data:
            reg = ((reg << 8) & mask) ^ table[((reg >> (m - 8)) ^ byte) & 0xFF]
        return reg

    def checksum(self, input: npt.ArrayLike) -> Array1D[np.integer]:
        r"""
        Computes the check bits of a message.

        Parameters:
            input: The message bits, highest degree first. Any length.

        Returns:
            output: The $m$ check bits, the coefficients of $X^m u(X) \bmod g(X)$, highest degree first.
        """
        m = self.num_check_bits
        r = self._shifted_remainder(input)
        return np.array([(r >> (m - 1 - i)) & 1 for i in range(m)], dtype=int)

    def append(self, input: npt.ArrayLike) -> Array1D[np.integer]:
        r"""
        Appends the check bits to a message.

        Parameters:
            input: The message bits, highest degree first.

        Returns:
            output: The message followed by its $m$ check bits.
        """
        bits = np.asarray(input, dtype=int).ravel()
        return np.concatenate([bits, self.checksum(bits)])

    def check(self, input: npt.ArrayLike) -> bool:
        r"""
        Verifies a received word.

        Parameters:
            input: The received bits (message followed by check bits).

        Returns:
            output: `True` if the last $m$ bits are the check bits of the preceding ones, `False` otherwise.
        """
        bits = np.asarray(input, dtype=int).ravel()
        m = self.num_check_bits
        if bits.size < m:
            return False
        return bool(np.array_equal(self.checksum(bits[:-m]), bits[-m:] & 1))
