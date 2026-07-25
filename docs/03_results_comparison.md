# 03 Results Comparison

| Scenario | Paper data | Current data | Paper setting | Current setting | Paper metric | Current metric | Directly comparable? | Main reason |
|---|---|---|---|---|---|---|---|---|
| RSA UMAP-HC | 1024-bit smart-card RSA, 1561 operations | FPGA no-delay RSA H5, superseded 1534 configured segments | UMAP 2D, 200 neighbors; HC; undisclosed seeds and several segmentation parameters | paper sliding, UMAP 2D, 200 neighbors, `min_dist=0.1`, average Euclidean HC, 5 seeds | accuracy about 99.8%, NMI 0.9805 | superseded historical run: mean accuracy 0.6739, best 0.8057, mean NMI 0.1271 | No | Device, trace source, old operation count, segmentation labels, code, and exact parameters are different or missing |
| Traditional baseline | Paper Table IV | Same FPGA H5 | paper-defined baseline | equidistant + PCA + K-Means | paper values vary by dataset | accuracy 0.6063, NMI 0.00002 | No | Paper baseline data and exact implementation are not public here |
| Segmentation ablation | Paper sliding segmentation | Same FPGA H5 | sliding segmentation equations | paper sliding + PCA + HC | not directly isolatable | accuracy 0.2881, NMI 0.1959 | No | Current sliding segmentation has an abnormal tail and relies on engineering assumptions |
| UMAP contribution | Paper UMAP-HC | Same FPGA H5 | UMAP + clustering | paper sliding + UMAP + K-Means/HC | not directly isolatable | UMAP+HC seed 0 accuracy 0.7327; UMAP+KMeans same seed 0 accuracy 0.7327 | No | UMAP embedding dominates seed-0 clustering output; labels are post-hoc only |
| K-Medoids diagnostic | Not the paper main method | Same FPGA H5 | not reported | paper sliding + UMAP + K-Medoids | not reported | accuracy 0.8207, NMI 0.2782, key exact false | No | Higher operation accuracy still violates RSA operation grammar |

## Interpretation

The historical 1534-operation runs above are superseded. The verified default
for `3-FPGA_noDelay_RSA.h5` is now 1536 operations: 1024 squares plus 512
multiplies from the full 1024-bit `0xF0`-repeated private exponent. New results
must be generated from that model before being cited as current.

Internal metrics are useful for diagnosing separation quality, but they are not operation accuracy and must not be reported as paper reproduction metrics.
