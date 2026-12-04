# Modified version of komm

This repository is a **modified version** of [komm](https://github.com/rwnobrega/komm) by Roberto W. Nobrega,
based on release v0.37.0 (tag `v0.37.0`). komm is licensed under the GNU General Public License, version 3 only
(see `LICENSE`, unchanged). This modified version is distributed under the same licence.

Changes begin on branch `iq-extension`, December 2026. Every change is a separate git commit after the
`v0.37.0` tag; `EXTENSIONS.md` lists each added block, where it came from and the evidence for it. The package
version carries the local suffix `+iq` so that it cannot be mistaken for an upstream release.

The additions were written for a block-by-block, compute-limited radio competition simulator ("IQ gym"):
synchronisation, channel estimation and equalisation, an LDPC code with incremental redundancy, interference
tools, hardware-impairment corrections, rate-limited "pipe" packing, radar processing and measurement helpers.
