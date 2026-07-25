# Current method boundary for SPA-GPT FPGA RSA

This project applies the UMAP-HC paper pipeline to SPA-GPT FPGA RSA traces.
It implements the workflow explicitly specified by the paper. For rough-peak
parameters, first/last boundary handling, and the last-segment completion
policy, where the paper is underspecified, it uses auditable engineering
choices.

It must not claim a fully blind experiment or complete equivalence to the
paper's original smart-card RSA experiment.

## Label-isolated locked rerun

Because the researcher has already inspected `D`, theoretical operation counts,
and historical run results, the formal rerun is not a fully blind test. The
formal rerun is named:

```text
label-isolated locked rerun
```

It must satisfy:

1. Lock all segmentation, UMAP, HC, and S/M mapping parameters before running.
2. During prediction, do not read `D`, reference operation counts, or true labels.
3. Do not choose parameters from post-hoc evaluation results.
4. Save the config, code/environment metadata, and SHA256 hashes of prediction artifacts.
5. If parameters are changed after evaluation, label the result as a new engineering variant and do not overwrite the locked rerun.

## Data provenance and 1536/1534

The full private-key theoretical sequence has 1536 operations only after
post-hoc reading of `/metadata/D` and applying the square-and-multiply rule:
1024 `S` operations plus 512 `M` operations.

SPA-GPT current GitHub README and official bug-fix commit
`f20744784be8a903cb185cade0bf35bd6b572e6b` state:

- FPGA noDelay original trace contains 1536 operations.
- The `for_paper` version removes the first two operations, so the post-hoc trace-specific reference count is 1534.

The older IACR archive statement with 1531/1529 is recorded as a historical
version conflict. This experiment adopts the corrected 1536/1534 provenance
statement, but only in post-hoc evaluation.

These counts must never be passed to rough peak detection, fine segmentation,
UMAP, HC, S/M mapping, or parameter selection.

`original`:

- post-hoc reference operation count = 1536

`for_paper`:

- post-hoc reference operation count = 1534
- leading operations removed = 2

The "first two operations removed" rule may only be used to crop the reference
sequence after the source/current-H5 version relationship is confirmed. If byte
order, bit order, exponent scan direction, or current-H5 provenance is not
confirmed, only operation counts may be discussed. Position-wise operation
accuracy, bit accuracy, and exact recovery must remain `null`.

Earlier 1534 results obtained by trying offsets, MSB rules, mapping strategies,
or by choosing whichever setting maximized accuracy remain superseded. The
reason is label leakage or post-hoc model selection; the number 1534 itself is
not inherently wrong for the provenance-confirmed `for_paper` reference count.

## H5 axis semantics

The local H5 stores `/traces/FPGA_RSA_noDelay_for_paper` natively as
`(3259392, 1)`. No H5 metadata confirms a `(1536, 2122)` operation matrix.

```text
3259392 = 1536 × 2122
```

is only a divisibility fact, not axis-semantics evidence. Fixed-block reshape
routes are disabled and must not be revived as main, control, or hypothesis
results for this task.

## Segmentation implementation

Fine segmentation implements Eq. (11)–(15) with a whole-trace prefix sum computed
once before all local rough-peak refinements. The same prefix sum is passed into
every local `refine_boundary` calculation. This is an equivalent performance
optimization and does not change the mathematical definitions:

- Eq. (11): signed `right_mean - left_mean`
- Eq. (12): `alpha_i = lambda_i + argmax(delta_r)`
- Eq. (13): signed reverse mean difference
- Eq. (14): `beta_(i-1) = lambda_i + argmax(delta_l) - L`
- Eq. (15): `s_i = midpoint(beta_(i-1), alpha_i)`

Rough peak thresholds, first/last boundary handling, midpoint rounding, and the
last-segment completion policy are implementation choices.

Length unification follows the paper rule: use the maximum detected segment
length and append subsequent continuous trace samples for shorter segments. It
does not use interpolation, resampling, zero padding, or truncation to the
minimum length in the main baseline.

## Prediction/evaluation isolation

Prediction accepts only trace datasets and writes fixed artifacts plus
`prediction_manifest.json` with SHA256 hashes. Evaluation reopens the H5,
verifies the manifest, reads `/metadata/D`, and writes post-hoc metrics.

Cluster S/M mapping follows the paper frequency rule: larger cluster maps to
`S`, smaller cluster maps to `M`. If cluster sizes are equal, the mapping is
unresolved and `D` must not be read to break the tie.
