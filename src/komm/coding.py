"""Error detection and correction. Soft bits (LLRs) are positive when the bit is more likely 0."""
import zlib

import numpy as np


def crc_append(bits):
    """Append a 32-bit CRC to a bit array (length must be a multiple of 8). Returns len(bits)+32 bits."""
    b = np.asarray(bits, np.uint8)
    c = zlib.crc32(np.packbits(b).tobytes())
    return np.concatenate([b, np.unpackbits(np.frombuffer(c.to_bytes(4, "big"), np.uint8))])


def crc_ok(bits):
    """True if the last 32 bits are the CRC of the rest (a random word passes once in 4 billion)."""
    b = np.asarray(bits, np.uint8)
    c = zlib.crc32(np.packbits(b[:-32]).tobytes())
    return bool(np.array_equal(b[-32:], np.unpackbits(np.frombuffer(c.to_bytes(4, "big"), np.uint8))))


def interleaver(n, seed=1):
    """A fixed pseudo-random permutation of 0..n-1. Send x[perm]; on receipt undo with deinterleave."""
    return np.random.default_rng([int(seed) % (2 ** 63), 3]).permutation(n)


def deinterleave(y, perm):
    """Inverse of x[perm]: returns x with x[perm] = y."""
    out = np.empty_like(np.asarray(y))
    out[perm] = y
    return out


def soft_combine(acc, idx, llr):
    """acc[idx] += llr, correct when idx repeats. For adding up the soft bits of several receptions of the same
    coded bits. Returns acc."""
    np.add.at(acc, idx, llr)
    return acc






class LDPCCode:
    r"""
    Low-density parity-check (LDPC) code of the systematic irregular repeat-accumulate family, with a vectorized normalized min-sum decoder. The code has dimension $k$ and length $n = \mathrm{round}(k / R)$, and a codeword is the message followed by $n - k$ parity bits. The code is determined by `(dimension, rate, seed)`, so both ends of a link construct the same one. Soft bits (L-values) are positive when the bit is more likely $0$.

    Any subset of the parity bits may be withheld (pass L-value $0$ for them): the code then acts as one of higher rate. It works within roughly $1.5$ to $2.5$ dB of capacity for $k$ of a few thousand or more and rates between $1/4$ and $3/4$.

    Parameters:
        dimension: The dimension $k$ of the code (number of message bits).

        rate: The design rate $R$. The default value is $0.5$.

        seed: Integer that selects the pseudo-random connections. The default value is $1$.

        col_weight: Number of parity checks each message bit takes part in. By default it is chosen from the rate.

        row_info: Minimum number of message bits in each parity check. By default it is $3$ for $R \geq 0.4$ and $2$ otherwise.

    Notes:
        - `encode(bits)` returns the $n$ coded bits.
        - `decode(llr, num_iterations=30, scale=0.8, stop=None)` returns `(message_bits, ok)`, where `ok` is `True` when every parity check is satisfied (decoding stops as soon as it is). At rates below about $0.4$ the message bits usually settle many iterations before the parity bits do; `stop`, a function of the tentative message bits returning `True` when they are acceptable (for instance a CRC test), ends decoding early.
        - Cost on the reference machine: construction about 7 million instructions for 33000 coded bits; decoding about 0.5 million instructions per iteration per 1000 coded bits at rate $1/2$ and 0.9 at rate $1/4$.

    Examples:
        >>> code = komm.LDPCCode(dimension=1000, rate=0.5, seed=1)
        >>> (code.dimension, code.length)
        (1000, 2000)
        >>> bits = np.random.default_rng(1).integers(0, 2, 1000).astype(np.uint8)
        >>> codeword = code.encode(bits)
        >>> noise = np.random.default_rng(2).standard_normal(2000)
        >>> received = (1.0 - 2.0 * codeword) + 0.7 * noise
        >>> decoded, ok = code.decode(2 * received / 0.49)
        >>> ok, bool(np.array_equal(decoded, bits))
        (True, True)
    """

    def __init__(self, dimension, rate=0.5, seed=1, col_weight=None, row_info=None):
        self.k = self.dimension = int(dimension)
        self.n = self.length = int(round(self.k / rate))
        self.m = m = self.n - self.k
        if row_info is None:
            row_info = 3 if rate >= 0.4 else 2
        if col_weight is None:                             # at least row_info message bits in every check
            col_weight = max(3, -(-row_info * m // self.k))
        r = np.random.default_rng([int(seed) % (2 ** 63), 21])
        ne = -(-self.k * col_weight // m) * m              # info edges, padded to a multiple of m
        e = np.concatenate([r.permutation(self.k) for _ in range(col_weight)])
        pad = self.n                                       # index of a dummy always-zero bit
        e = np.concatenate([e, np.full(ne - len(e), pad)])
        # spread the edges so that the copies of one message bit land in different checks
        A = e.reshape(-1, m).T.copy()                      # (m, a) message bits of each check
        self.A = A
        p = self.k + np.arange(m)
        prev = np.concatenate([[pad], p[:-1]])
        self.E = np.concatenate([A, p[:, None], prev[:, None]], 1)       # (m, d) variable index of every edge
        self.d = self.E.shape[1]

    def encode(self, bits):
        b = np.concatenate([np.asarray(bits, np.uint8), [0]]).astype(np.uint8)   # pad index -> 0
        s = np.bitwise_xor.reduce(b[np.minimum(self.A, self.k)], axis=1)
        return np.concatenate([b[:self.k], np.bitwise_xor.accumulate(s)]).astype(np.uint8)

    def decode(self, llr, num_iterations=30, scale=0.8, stop=None):
        n, E, d = self.n, self.E, self.d
        ch = np.concatenate([np.clip(np.asarray(llr, np.float64), -30, 30), [1e3]])   # dummy bit is surely 0
        Ef = E.ravel()
        c2v = np.zeros(E.shape)
        tot = ch
        ok = False
        ar = np.arange(E.shape[0])
        for it in range(num_iterations):
            v = tot[E] - c2v
            a = np.abs(v)
            i1 = np.argmin(a, 1)
            m1 = a[ar, i1]
            a[ar, i1] = np.inf
            m2 = a.min(1)
            sg = np.where(v < 0, -1.0, 1.0)
            ps = np.prod(sg, 1)
            mag = np.broadcast_to(m1[:, None], E.shape).copy()
            mag[ar, i1] = m2
            c2v = scale * mag * ps[:, None] * sg
            tot = ch + np.bincount(Ef, weights=c2v.ravel(), minlength=n + 1)
            hard = tot < 0
            if not (hard[E].sum(1) & 1).any():
                ok = True
                break
            if stop is not None and it % 3 == 2 and stop(hard[:self.k].astype(np.uint8)):
                ok = True
                break
        return (tot[:self.k] < 0).astype(np.uint8), ok


class StreamDecoder:
    """An LDPCCode decoder that keeps its messages between calls, for a receiver that gets the soft bits a piece at a
    time and tries to decode after each piece. step(llr) continues from where the previous step stopped instead of
    starting cold, runs at least min_iterations, and goes on (up to max_iterations) only while the decoder is still
    converging: while the mean magnitude of the bit totals grew by more than the factor `growth` in the last
    iteration (growth 0 always runs to max_iterations). Returns (message_bits, ok, iterations_run); ok means every
    parity check is satisfied, or `stop(bits)` returned true (it is asked every third iteration, as in
    LDPCCode.decode). llr is the full vector of accumulated soft bits (zeros where nothing arrived yet), which may
    change between steps as more arrives. Measured on a rate-1/4 code of 4096 message bits fed 1024 coded bits per
    step at -1 dB, 12 trials: a cold 30-iteration decode after every piece that skips steps above rate 0.62 delivered at
    median step 9 with 108 iterations in total; this decoder with the defaults and the same skip delivered at median
    step 10 with 39 (a third of the compute, one step later). Keeping the messages without the convergence gate
    (growth 0, 30 iterations) saved almost nothing (274 against 288 without the skip): the saving is the gate.
    Limits: messages left from a step in which the soft bits were
    badly wrong (a burst of interference later corrected by more copies) can hold a wrong decision for some
    iterations; reset() starts cold. The iteration that confirms success costs the same as any other.
    Cost per iteration as LDPCCode.decode."""

    def __init__(self, code):
        self.code = code
        self.reset()

    def reset(self):
        self._c2v = np.zeros(self.code.E.shape)

    def step(self, llr, min_iterations=5, max_iterations=14, growth=1.03, scale=0.8, stop=None):
        code = self.code
        n, E = code.n, code.E
        ch = np.concatenate([np.clip(np.asarray(llr, np.float64), -30, 30), [1e3]])
        Ef = E.ravel()
        ar = np.arange(E.shape[0])
        c2v = self._c2v
        tot = ch + np.bincount(Ef, weights=c2v.ravel(), minlength=n + 1)
        ok, used, last = False, 0, float(np.mean(np.abs(tot[:n])))
        for it in range(int(max_iterations)):
            v = tot[E] - c2v
            a = np.abs(v)
            i1 = np.argmin(a, 1)
            m1 = a[ar, i1]
            a[ar, i1] = np.inf
            m2 = a.min(1)
            sg = np.where(v < 0, -1.0, 1.0)
            ps = np.prod(sg, 1)
            mag = np.broadcast_to(m1[:, None], E.shape).copy()
            mag[ar, i1] = m2
            c2v = scale * mag * ps[:, None] * sg
            tot = ch + np.bincount(Ef, weights=c2v.ravel(), minlength=n + 1)
            used = it + 1
            hard = tot < 0
            if not (hard[E].sum(1) & 1).any():
                ok = True
                break
            if stop is not None and it % 3 == 2 and stop(hard[:code.k].astype(np.uint8)):
                ok = True
                break
            now = float(np.mean(np.abs(tot[:n])))
            if used >= min_iterations and now <= growth * last:
                break
            last = now
        self._c2v = c2v
        return (tot[:code.k] < 0).astype(np.uint8), ok, used


class IncrementalRedundancy:
    r"""
    Incremental redundancy on top of an [LDPC code](/ref/LDPCCode). One low-rate mother code is sent a piece at a time in a fixed order: the message bits first, then parity bits taken evenly from across the whole codeword, then the whole codeword again. The receiver accumulates the soft bits of whatever has arrived and attempts to decode; the more pieces, the lower the effective rate. Later transmissions therefore carry *fresh parity* instead of repeating bits already sent, until the mother code is exhausted. Both ends construct it from `(dimension, min_rate, seed)`.

    Parameters:
        dimension: The number of message bits $k$.

        min_rate: The rate of the mother code, the lowest rate reachable before bits repeat. The default value is $0.25$.

        seed: Integer that selects the code. The default value is $1$.

    Notes:
        - `positions(start, count)` returns the indices of the coded bits forming the piece that starts at stream offset `start`.
        - `encode(bits)` returns the full mother codeword (index it with `positions`).
        - `add(start, llr)` accumulates the soft bits of a received piece.
        - `decode(num_iterations=30, stop=None)` returns `(message_bits, ok)` from everything added so far.
        - `received_rate()` returns $k$ divided by the number of distinct coded bits received so far.

    Examples:
        >>> ir = komm.IncrementalRedundancy(dimension=1000, min_rate=0.25, seed=1)
        >>> bits = np.random.default_rng(1).integers(0, 2, 1000).astype(np.uint8)
        >>> codeword = ir.encode(bits)
        >>> for start in (0, 1000, 2000):  # three pieces, sent in turn
        ...     piece = codeword[ir.positions(start, 1000)]
        ...     ir.add(start, 8.0 * (1.0 - 2.0 * piece))
        >>> round(ir.received_rate(), 3)
        0.333
        >>> decoded, ok = ir.decode()
        >>> ok, bool(np.array_equal(decoded, bits))
        (True, True)
    """

    def __init__(self, dimension, min_rate=0.25, seed=1):
        self.code = LDPCCode(dimension, min_rate, seed)
        self.k, self.n = self.code.k, self.code.n
        m = self.n - self.k
        # parity order: bit-reversed-like stride so that any prefix is spread evenly over the accumulator chain
        j = np.arange(m)
        nb = max(int(np.ceil(np.log2(max(m, 2)))), 1)
        rev = np.zeros(m, np.int64)
        for b in range(nb):
            rev |= ((j >> b) & 1) << (nb - 1 - b)
        self.order = np.concatenate([np.arange(self.k), self.k + np.argsort(rev, kind="stable")])
        self.acc = np.zeros(self.n)
        self.seen = np.zeros(self.n, np.bool_)

    def positions(self, start, count):
        return self.order[(start + np.arange(count)) % self.n]

    def encode(self, bits):
        return self.code.encode(bits)

    def add(self, start, llr):
        p = self.positions(start, len(llr))
        np.add.at(self.acc, p, llr)
        self.seen[p] = True

    def received_rate(self):
        return self.k / max(int(self.seen.sum()), 1)

    def decode(self, num_iterations=30, stop=None):
        return self.code.decode(self.acc, num_iterations, stop=stop)



def chunks_encode(bits, chunk_bits):
    """Cut a message into independently verifiable chunks. Returns an array (num_chunks, 8 + chunk_bits + 16):
    each row is an 8-bit chunk number, chunk_bits message bits (the last chunk zero padded) and a 16-bit check
    over both. A node that cannot see the whole message (or lacks the means to decode all of it) can still
    confirm single chunks and pass on only confirmed ones. At most 256 chunks."""
    b = np.asarray(bits, np.uint8)
    n = -(-len(b) // chunk_bits)
    if n > 256:
        raise ValueError("at most 256 chunks")
    body = np.zeros((n, chunk_bits), np.uint8)
    body.ravel()[:len(b)] = b
    rows = []
    for i in range(n):
        head = np.unpackbits(np.array([i], np.uint8))
        payload = np.concatenate([head, body[i]])
        c = zlib.crc32(np.packbits(payload).tobytes()) & 0xFFFF
        rows.append(np.concatenate([payload, np.unpackbits(np.array([c >> 8, c & 255], np.uint8))]))
    return np.array(rows, np.uint8)


class ChunkAssembler:
    """Collects chunks made by chunks_encode. add(row_bits) checks one received row (hard bits) and stores it if
    its check passes, returning the chunk number or None; `complete` is True once every chunk is held;
    message() returns the num_bits message bits (zeros where a chunk is missing); missing() lists absent chunk
    numbers. A wrong row passes the 16-bit check about once in 65536.

    Parameters:
        num_bits: message length in bits.
        chunk_bits: message bits per chunk, as given to chunks_encode."""

    def __init__(self, num_bits, chunk_bits):
        self.num_bits, self.chunk_bits = int(num_bits), int(chunk_bits)
        self.num_chunks = -(-self.num_bits // self.chunk_bits)
        self.body = np.zeros((self.num_chunks, self.chunk_bits), np.uint8)
        self.have = np.zeros(self.num_chunks, np.bool_)

    def add(self, row_bits):
        r = np.asarray(row_bits, np.uint8) & 1
        if len(r) != 8 + self.chunk_bits + 16:
            return None
        c = zlib.crc32(np.packbits(r[:-16]).tobytes()) & 0xFFFF
        if not np.array_equal(r[-16:], np.unpackbits(np.array([c >> 8, c & 255], np.uint8))):
            return None
        i = int(np.packbits(r[:8])[0])
        if i >= self.num_chunks:
            return None
        self.body[i], self.have[i] = r[8:-16], True
        return i

    @property
    def complete(self):
        return bool(self.have.all())

    def missing(self):
        return np.flatnonzero(~self.have)

    def message(self):
        return self.body.ravel()[:self.num_bits].copy()
