# Synthetic reference values

Source: [Sun and Kudo, author manuscript](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/79009/sun.pdf), [DOI](https://doi.org/10.1007/s10044-018-0711-6). The extraction used PDF pages 15 and 16, printed pages 14 and 15. SHA-256 of the 22-page PDF is `c83b24514737f3b9686bae0ae8b48e0cab27f74b2be49655357aa84a144da1fc`.

- `synth_targets.csv` contains Figure 8 at the settings in Section 7.3, r = 0.15 for the first four problems and r = 0.05 for the two 60-label problems.
- `synth_fig8_sweep.csv` contains the six plotted r values from 0.05 through 0.30. The panel scales are [0.25, 0.70] for exact match, [0.35, 0.75] for instance Jaccard, [0.45, 0.75] for macro F1 and [0.45, 0.85] for micro F1. In legend order, the six curves are Data40-10 (magenta star), Data80-10 (red diamond), Data120-20 (blue square), Data160-20 (green circle), Data400-60 (purple asterisk) and Data800-60 (black triangle).
- `synth_fig9.csv` contains Figure 9(a) Accuracy and Figure 9(b) learning seconds. Both panels start at zero and peak at 0.8 and 3, respectively. Within a group the four bars run from PACC (purple) through PACC-MLIG (cyan), PACC-MLCFS (green) and PACC-LDF (yellow).

Values were recovered by linearly mapping the original vector line vertices and bar tops against their panel bounds. Independent PyMuPDF and pdfplumber readings of all 192 coordinates agreed to within 0.000001 after CSV rounding. Six decimals preserve the digitization. For comparisons, use about three decimals and flag margins within 0.0005 as borderline. This numerical tolerance does not quantify sampling variation. The article does not give synthetic fold assignments or unrounded tables.

## Interpretation

Figure 9 PACC-LDF Accuracy differs from the corresponding Figure 8 points by up to 0.0144. Both should be disclosed. Matching both requires meeting the larger of the two values. For Data120-20, Figure 8 has Exact-Match above Accuracy at every r. This cannot occur with a common set of predictions and folds when an empty truth and prediction score one for Jaccard. The plotted targets can still be compared separately. The figures alone cannot establish why they differ.

Figure 9 gives an Accuracy increase of at least 11.7% relative to PACC on each problem. However, Data40-10 shows PACC-MLIG roughly 0.0009 above PACC-LDF, and Data400-60 shows a tie between PACC-LDF and PACC-MLCFS. On Data120-20, PACC-MLCFS appears about 0.011 seconds faster in training. Any new timing claim requires same-machine, matched implementations, including feature selection and calibration.

Equation (19) controls the per-label MLIG prefilter fraction before MLCFS. Section 7.4.2 discusses roughly 60% removal in Scene and Emotions, and at least 80% removal in the other real datasets. Figure 12 gives mean label-specific retention of 27.3% in Emotions and 10.4% in Medical. These are empirical averages. They are distinct from the union of columns read for all labels. A dense auxiliary predictor still reads all features even if the polytree uses sparse masks.
