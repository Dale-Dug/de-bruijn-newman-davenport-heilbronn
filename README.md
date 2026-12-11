# The exact de Bruijn–Newman constant of the Davenport–Heilbronn function

Dale James Raymond · 7 December 2026 · Version 1.1.0

The preprint identifies the de Bruijn–Newman constant of the Davenport–Heilbronn function with its last double-zero time. In the paper’s wide heat normalisation,

```text
0.230607361896454609860659507485 < Λ_DH < 0.230607361896454609860659507486.
```

The contribution is the global exclusion: the proof shows that no quartet at any height lands later. The argument is unconditional and computer-assisted; this is a preprint, not a peer-reviewed or formally verified result.

## Paper and verification

- [Zenodo v1.1.0: revised paper, LaTeX source and computational supplement](https://doi.org/10.5281/zenodo.24926720)
- [Zenodo v1.0.1: original paper and frozen reproducibility archive](https://doi.org/10.5281/zenodo.24765246)

Version 1.1.0 clarifies the passage from the polynomial flows to the full heat flow in Theorem 8.4, updates related work, and acknowledges Pedro J. Cáceres for checking that argument. The result and computational certificates are unchanged. Read the standalone revised PDF; the unchanged supplement retains the earlier PDF for reproducibility.

The marked-quartet contraction method was developed in the companion [Epstein zeta paper](https://doi.org/10.5281/zenodo.24741562). This deposit is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Checker source for reviewers

Start with the [paper-to-code map](REVIEW_MAP.md) for line links. The [source tree](source/) contains byte-for-byte copies of selected public checker and consumer code. No certificate arrays, receipts, archives or bundled runtimes are in this tree. Follow the Zenodo release's reproducibility guide for executable checks.

Run `python3 check_source.py` to verify the mirror's [source manifest](SOURCE_MANIFEST.json), or pass the pinned Zenodo ZIP as an argument to compare every file against its archive member. This checks source identity, not the proof or numerical replay.
