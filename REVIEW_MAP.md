# Davenport–Heilbronn: paper-to-code map

The [revised paper](https://doi.org/10.5281/zenodo.24926720) clarifies Theorem 8.4 without replacing the computational certificates. These sources are byte-identical copies from the [frozen v1.0.1 distribution](https://doi.org/10.5281/zenodo.24765246), including selected code from its two nested archives.

| What to review | Where to start |
| --- | --- |
| Publication inventory and saved receipts | [Publication verifier](source/release/verification/verify_publication.py#L70) and [extraction/checking driver](source/release/verification/verify_publication.py#L112) |
| Marked double zero and contraction inputs | [Collision](source/completed/package/dh_analytic/dh_collision.py#L55), [moving disks](source/completed/package/dh_analytic/dh_moving_disks.py), [marked endpoint](source/completed/package/dh_analytic/dh_marked_endpoint.py) |
| Shifted-theta core | [FFT bridge driver](source/completed/package/dh_exact_bridge/dh_fft_bridge.py#L122) and [quadrature](source/completed/package/dh_exact_bridge/dh_quadrature.py) |
| Large finite bridge and winding receipts | [Producer](source/completed/package/dh_afe_fast/run_validated_bridge.py#L218) and [independent block consumer](source/completed/package/dh_afe_fast/independent_winding_audit.py#L113) |
| Theorem 8.4 and the global implication | [Revised manuscript](https://doi.org/10.5281/zenodo.24926720); code and saved receipts do not replace the analytic argument |

For executable checks, use the complete unpacked release and its `REPRODUCIBILITY.txt`. The Git tree is for code review; it omits data, generated results, exploratory scripts and working-directory-specific audit helpers.
