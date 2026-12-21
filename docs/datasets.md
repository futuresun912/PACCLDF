# Benchmark data

This manifest describes the inputs used to compare with [Sun and Kudo (2019)](https://doi.org/10.1007/s10044-018-0711-6), Tables 2 and 5. The repository contains a downloader and checksums. Each dataset remains with its publisher. Consult the original dataset terms before use or redistribution.

## Prepare the files

From the repository root, run the following in a Python 3.12 environment with the system libarchive shared library installed. The preparation script was tested with libarchive 3.7.4. Only Birds and Rcv1s1 use that library to read RAR archives. MATLAB training, inference and evaluation use the resulting MAT files directly.

```sh
python -m pip install -r benchmarks/requirements-data.txt
python benchmarks/fetch_data.py --out data --cache raw
```

To prepare a subset, append lowercase names such as `scene birds`. The cache is optional. Use a separate directory for cached originals because some source and output filenames coincide. To reproduce all files without network access, run the following with a populated cache.

```sh
python benchmarks/fetch_data.py --out data --cache raw --offline
```

[fetch_data.py](../benchmarks/fetch_data.py) lists the SHA-256 digest of every original download. It verifies bytes before parsing, validates the counts below and refuses to overwrite mismatched matrices. Each `data/<name>.mat` contains double-precision `data` of size N × M and binary `target` of size L × N. The script keeps source rows, including duplicates and empty label sets. It applies no normalization, imputation or sampling. Keep both data directories out of version control.

## Source files and transformations

- [MLC_toolbox](https://github.com/futuresun912/MLC_toolbox/tree/b8f081678669539c90b90ac78e957cb7c7306eec/dataset/matfile) supplies the same-named MAT files for Emotions, Scene, Yeast, Genbase, Medical, Enron, Corel16k1, Bibtex and Corel5k. The script preserves their values and ordering. For Genbase, a separate comparison with [Mulan genbase.rar](https://downloads.sourceforge.net/project/mulan/datasets/genbase.rar) confirmed exact agreement after excluding the unique protein identifier. All 662 identifiers are distinct.
- [Mulan birds.rar](https://downloads.sourceforge.net/project/mulan/datasets/birds.rar) contains two files. Concatenate the train and test ARFF rows in that order before creating the cross-validation folds. The 19 labels are last. The location field retains its numeric category codes.
- [MEKA LLOG-F.arff](https://downloads.sourceforge.net/project/meka/Datasets/LLOG-F.arff) declares `LangLog: -C 75`. The first 75 columns are labels. The other 1,004 are features. Splitting at this boundary gives 1,723 positive assignments. Using the unmodified toolbox `languagelog.mat` target would give 23,266 and would put labels in the features.
- [Mulan rcv1subset1.rar](https://downloads.sourceforge.net/project/mulan/datasets/rcv1subset1.rar) supplies 47,236 numeric columns. The toolbox `rcv1s1.mat` provides a binary mask for each of 944 selected columns. The script checks label and row alignment, then matches each binary column to the unique Mulan column with exactly the same nonzero document indices. It retains the original numeric values in toolbox column order. All 944 matches are unique. This is a fixed, externally selected feature set. The upstream selection procedure is unknown, so we cannot rule out selection using held-out labels or confirm that the paper used these exact columns.

## Observed counts

N denotes instances, M features and L labels. Pos counts positive assignments. Sets counts distinct binary label rows, including the empty set if present. Empty counts instances with no assigned label. Repeat X and Repeat XY count rows after the first occurrence of each feature vector and of each feature–label pair, respectively.

| Dataset | N | M | L | Pos | Sets | Empty | Repeat X | Repeat XY |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| emotions | 593 | 72 | 6 | 1108 | 27 | 0 | 0 | 0 |
| scene | 2407 | 294 | 6 | 2585 | 15 | 0 | 9 | 7 |
| yeast | 2417 | 103 | 14 | 10241 | 198 | 0 | 0 | 0 |
| birds | 645 | 260 | 19 | 654 | 133 | 294 | 0 | 0 |
| genbase | 662 | 1185 | 27 | 829 | 32 | 0 | 456 | 455 |
| medical | 978 | 1449 | 45 | 1218 | 94 | 0 | 11 | 9 |
| enron | 1702 | 1001 | 53 | 5750 | 753 | 0 | 141 | 27 |
| languagelog | 1460 | 1004 | 75 | 1723 | 304 | 207 | 204 | 204 |
| rcv1s1 | 6000 | 944 | 101 | 17278 | 1028 | 0 | 29 | 16 |
| corel16k1 | 13766 | 500 | 153 | 39353 | 4803 | 0 | 1 | 0 |
| bibtex | 7395 | 1836 | 159 | 17762 | 2856 | 0 | 40 | 15 |
| corel5k | 5000 | 499 | 374 | 17610 | 3175 | 0 | 2 | 1 |

## Comparability with Table 2

All sample and label counts agree. Cardinality is Pos/N and density is Pos/(N × L). The table below records differences at the paper's precision. The imbalance ratio (IR) and its coefficient of variation (CVIR) use equation (9), including the sample standard deviation.

| Dataset | Statistic | Observed | Table 2 |
| --- | --- | ---: | ---: |
| emotions | Cardinality | 1.868 | 1.869 |
| yeast | IR / CVIR | 7.197 / 1.884 | 6.623 / 1.763 |
| genbase | Features | 1185 | 1186 |
| languagelog | Label sets | 304 | 286 |
| rcv1s1 | Label sets | 1028 | 837 |
| rcv1s1 | IR / CVIR | 54.492 / 2.081 | 59.333 / 2.380 |
| corel16k1 | Label sets | 4803 | 1791 |
| corel16k1 | IR / CVIR | 34.155 / 0.809 | 34.890 / 0.815 |

The Yeast matrix agrees with Mulan’s yeast.arff despite the imbalance statistics above. The [Mulan catalogue](https://mulan.sourceforge.net/datasets-mlc.html) also lists 1,028 label sets for RCV1-v2 subset 1. The published fold membership is unavailable. Treat the paper comparisons as comparisons of reported means across separate experiments. Random row splits can put identical records on both sides of a fold, particularly in Genbase and LanguageLog. All 204 repeated LanguageLog rows have empty label sets. Exact-match and Jaccard scores on these data are sensitive to handling of empty predictions and targets.
