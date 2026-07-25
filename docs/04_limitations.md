# 04 Limitations

## Missing or uncertain materials

- No official UMAP-HC source code was found in the local SPA-GPT material.
- `readH5.py` and `readH5.m` only enumerate and plot H5 datasets; they do not implement UMAP-HC.
- No segmentation boundary labels are present in the H5.
- No per-operation square/multiply labels are present in the H5.
- The paper does not publish random seeds, full software versions, `min_dist`, all rough/fine segmentation parameters, or full RSA parsing edge cases.
- The paper's RSA experiment is a smart-card scenario with 1561 operations. The available H5 is FPGA noDelay RSA and has a different length/metadata situation.

## Data provenance and 1536/1534 boundary

SPA-GPT current GitHub README and official bug-fix commit
`f20744784be8a903cb185cade0bf35bd6b572e6b` state that FPGA noDelay original has
1536 operations and that the `for_paper` version removes the first two
operations. Therefore the trace-specific post-hoc reference counts used by this
project are:

- `original`: 1536 operations
- `for_paper`: 1534 operations, with `leading_operations_removed = 2`

The older IACR archive statement with 1531/1529 is treated as a historical
version conflict. The previous local interpretation that promoted
`3259392 = 1536 × 2122` into a fixed operation matrix is also superseded:
the H5 stores `/traces/FPGA_RSA_noDelay_for_paper` as a continuous
`(3259392, 1)` column vector and does not provide axis metadata proving
`(1536, 2122)` operation rows.

These counts are post-hoc-only references. They must not be used by rough peak
detection, fine segmentation, UMAP, HC, S/M mapping, or parameter selection.
If byte order, bit order, exponent scan direction, or current-H5 provenance is
not confirmed, position-wise operation accuracy, NMI, bit accuracy, and exact
recovery remain `null`.

Earlier 1534 results obtained by trying offsets, MSB rules, mapping strategies,
or selecting by accuracy are superseded because of label leakage or post-hoc
selection, not because the trace-specific count 1534 is inherently invalid.

## Preprocessing boundary

The main baseline does not reapply SPA-GPT low-pass filtering and does not
delete leading operations during prediction. Both `for_paper` and `original`
are processed through the UMAP-HC paper-style sliding average / segmentation /
UMAP / HC chain. Any extra low-pass-filtered variant must be reported as a
separate engineering variant and cannot replace the locked rerun by accuracy.

## Label-leakage control

The prediction pipeline does not read `/metadata/D` values. Labels are derived
from `/metadata/D` only in the explicit post-hoc evaluation stage after
prediction artifacts and SHA256 hashes have been written.

## Conclusion boundary

This project supports a paper-description method-transfer pipeline on the
available H5: trace input, sliding segmentation, paper-style segment length
unification, UMAP, hierarchical clustering, S/M mapping, strict and robust RSA
decoding, recovered key-bit/hex output, and post-hoc comparison.

It does not reproduce the paper's reported RSA numeric result because the same
data, labels, code, seeds, and parameters are not available.
