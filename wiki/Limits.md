# Limits

A call from ProteoForge is a statistical statement about one peptide, relative to the other peptides of its protein, under one normalization and one model. The limits below are the ones to know before relying on a result. Several of them can be seen on the example, and are run here.

The examples start in the folder that the [Quick start](Quick-Start) leaves.

## What a call says

- **It is relative.** A peptide is discordant when it changes differently from its siblings. A change that all peptides of a protein share is not a discordance, however large it is, and ProteoForge is not a test of differential abundance of proteins. In a small table the normalization can still make a shared change look unequal ([The table](#the-table)).
- **It has no size and no direction of its own.** A call and its p-values say only that a peptide changed differently from its siblings. Which way and by how much is in the profile table of the results folder, as each peptide's median log2 intensity in each condition ([Results](Results#the-profile-table)).
- **A dPF is a candidate.** It says that a group of peptides left the rest of the protein together, or, as `dPF_-1`, that one peptide did. The article behind ProteoForge describes dPFs as candidate proteoforms for further biological validation, and names artifacts of sample preparation, such as missed cleavages, among the things that can confound them ([Ergin et al. 2026](https://doi.org/10.1021/acs.jproteome.5c01235)).
- **A cluster alone is nothing.** Every tested protein is clustered, and with the default settings a protein of four or more peptides is split into at least two clusters. Only a cluster that holds a discordant peptide becomes a dPF ([Clusters and dPFs](Clusters-and-dPFs)).

## When much of a protein changes

The siblings are the reference, so the test needs most of the protein to stay put. When the changed peptides are no longer a minority, it cannot tell which side changed.

In the example two of the six peptides of `PROT_A` rise. Save this as `majority.py`: it lets a third and then a fourth peptide rise by the same amount, and prints who is called.

<!-- file: majority.py -->
```python
import warnings

import polars as pl

from proteoforge import Config, discover

warnings.simplefilter("ignore")
config = Config.from_yaml_path("config.yaml")
table = pl.read_csv("peptides.csv")
treated = pl.col("sample_id").str.starts_with("treat_")

for label, more in (("2 of 6 rise", []), ("3 of 6 rise", ["A4"]), ("4 of 6 rise", ["A3", "A4"])):
    rise = pl.col("peptide_id").is_in(more) & treated
    changed = table.with_columns(
        intensity=pl.when(rise).then(pl.col("intensity") + 1.0).otherwise(pl.col("intensity"))
    )
    peptides = discover(changed, config).peptides.filter(pl.col("protein_id") == "PROT_A")
    called = peptides.filter("is_discordant")["peptide_id"].to_list()
    print(f"{label}: called {called}")
```

```console
$ python majority.py
2 of 6 rise: called ['A2', 'A5']
3 of 6 rise: called []
4 of 6 rise: called ['A1', 'A6']
```

In this run, nothing is called when half of the peptides changed. With four of six changed, the two peptides that did not change are called, and they form the dPF. The test compares each peptide with the rest of its protein, so a call says that a peptide differs from most of its protein. It does not say which of the two sides changed.

The article states this limit for its robust model: when half or more of the peptides deviate, the fit can no longer tell the discordant group from the baseline, and results deserve caution where more than 40 percent of a protein's peptides are flagged (its Discussion and Supplementary Note 4). Under `wls` with every value at weight 1, the reference side is lost earlier: on this table two peptides that rise together are already not called ([Discordance](Discordance#rlm-or-wls)).

## False calls

`fdr` is the threshold that the adjusted p-values are compared with. ProteoForge does not check, on your table, that the share of false calls stays below it. The article reports null simulations for the method, in which 4.7 to 4.9 percent of the raw p-values fall below 0.05 and the false positive rate after the two corrections is 0.0000 (Supplementary Notes 2 and 3). A table of your own can differ from those in its imputation, its number of replicates, the sizes of its proteins, and its noise.

A null split measures it on your data. Take one condition with at least four replicates, declare two of them one condition and the rest another, and run. If the replicates were run alike, nothing differs between the two halves, so every call is a false one.

Here the split is run on a table in which nothing can be found: 60 proteins of six peptides, each peptide at its own level, in four replicates of one condition with independent noise. Save this as `null.py`:

<!-- file: null.py -->
```python
import numpy as np
import polars as pl

rng = np.random.default_rng(1)
rows = [
    {
        "protein_id": f"P{protein:02d}",
        "peptide_id": f"p{peptide}",
        "sample_id": f"rep_{replicate}",
        "intensity": round(level + rng.normal(0.0, 0.2), 2),
    }
    for protein in range(60)
    for peptide, level in enumerate(rng.normal(24.0, 1.5, size=6))
    for replicate in (1, 2, 3, 4)
]
pl.DataFrame(rows).write_csv("one-condition.csv")
```

<!-- file: split.yaml -->
```yaml
control_condition: first
conditions:
  first: [rep_1, rep_2]
  second: [rep_3, rep_4]
input_is_log2: true
```

```console
$ python null.py
$ proteoforge run one-condition.csv --config split.yaml --out split
Wrote split: 60 proteins, 360 peptides, 1 discordant peptides.
$ awk -F '\t' 'NR > 1 && $3 < 0.05 { n++ } END { print n, "of", NR - 1, "raw p-values below 0.05" }' split/peptides.tsv
19 of 360 raw p-values below 0.05
$ awk -F '\t' '$6 == "true" { printf "%s %s raw p-value %.1e\n", $1, $2, $3 }' split/peptides.tsv
P00 p4 raw p-value 8.7e-15
$ grep '^P00,p4,' one-condition.csv
P00,p4,rep_1,25.62
P00,p4,rep_2,25.56
P00,p4,rep_3,24.82
P00,p4,rep_4,24.98
```

One peptide is called, and there is nothing to find. Its two pairs of values happened to land 0.7 apart, and the test gave that a p-value of 8.7e-15.

One table says little, so the same script was run with the seeds 0 to 59, and again in every combination of three variations: eight replicates, `rep_1` to `rep_8`, with the first four as one half; 90 proteins of four peptides or 15 proteins of 24, which keeps 360 peptides in a table; and `model: wls` in the config, with a `weight` column of 1 in the table. Each row pools the 21,600 raw p-values of sixty tables:

| Model | Peptides per protein | Replicates per half | Below 0.05 | Below 0.01 | Below 0.001 | False calls |
| ----- | -------------------: | ------------------: | ---------: | ---------: | ----------: | ----------: |
| `rlm` |                    4 |                   2 |      7.58% |      2.75% |       0.91% |          15 |
| `rlm` |                    4 |                   4 |      6.01% |      1.80% |       0.41% |           1 |
| `rlm` |                    6 |                   2 |      6.99% |      2.12% |       0.49% |           4 |
| `rlm` |                    6 |                   4 |      5.99% |      1.61% |       0.31% |           1 |
| `rlm` |                   24 |                   2 |      5.80% |      1.45% |       0.23% |           0 |
| `rlm` |                   24 |                   4 |      5.38% |      1.20% |       0.18% |           0 |
| `wls` |                    4 |                   2 |      5.53% |      1.32% |       0.21% |           0 |
| `wls` |                    4 |                   4 |      5.21% |      1.23% |       0.19% |           0 |
| `wls` |                    6 |                   2 |      5.59% |      1.19% |       0.14% |           0 |
| `wls` |                    6 |                   4 |      5.11% |      1.25% |       0.15% |           0 |
| `wls` |                   24 |                   2 |      5.03% |      1.07% |       0.14% |           0 |
| `wls` |                   24 |                   4 |      5.08% |      1.06% |       0.12% |           0 |

- A calibrated test puts 5%, 1%, and 0.1% of its p-values below the three levels.
- Under `rlm`, the default, more p-values are small than that. The excess grows toward the small levels, and toward small proteins with few replicates: with four peptides per protein and two replicates per half, 0.91% of the p-values are below 0.001, nine times the nominal share, and 15 peptides are called in the sixty tables.
- The robust test compares its statistic with a chi-square distribution. That reference treats the estimated noise as known, which is close to true only for a fit with many rows. A protein brings its peptides times the samples as rows, and on independent noise the shares come closer to nominal as that number grows.
- Under `wls` the shares are closer to nominal at every size, about twice the nominal one at the most, and no peptide is called in these tables. It is also the model that does not call peptides that change together ([Discordance](Discordance#rlm-or-wls)).
- The false calls are few among the 21,600 tests of a row, because the two correction steps are strict; each of the sixty tables is corrected on its own. Under `rlm` they are not zero for the smaller proteins.

These tables are independent noise, the one kind of data the model describes exactly. Measured data have what the model leaves out: peptides with noise of their own, imputed values, subjects that differ, and peptides that vary together. On measured data the false calls can be far more than this table shows, and they need not fall as samples are added.

Run the split on a condition of your own, with your imputation and your model, and read both numbers: the share of small raw p-values, and the calls. The number of calls in the split is the number to hold against the calls of the real comparison, and a split with as many samples per half as the real comparison is the one to trust.

## Imputation

- **The table must be complete.** A missing value is rejected, and ProteoForge does not impute ([Input table](Input-Table#what-is-rejected)).
- **The calls depend on the imputation.** Under `rlm` an imputed value is a number like any other; under `wls` it counts with its weight. Either way a peptide that was filled in low for a whole condition can be called, as `B3` is on [Imputation and weights](Imputation-and-Weights#what-wls-does-with-it).
- **RLM does not know which values were imputed.** It gives less weight to values far from the fit, whatever their origin.
- **The WLS weights are a heuristic.** They follow a rule and are not estimated from the data, and the article calls its scheme a heuristic approximation (Supplementary Note 1).
- **WLS counts every row.** Its test takes the residual degrees of freedom from the number of rows, including rows whose weight is close to zero. With many imputed values, that makes its p-values smaller than a fit on the measured rows alone would give.

## The design

- **Two or more conditions, two or more samples in each.** Fewer are rejected.
- **No pairing, no batch, no covariate.** The model has terms for the condition, for the target peptide, and for their interaction, and none for a subject, a batch, or a covariate. A paired design is analyzed as if its samples were independent.
- **The control matters.** With the default centering the results depend on which condition is the control; `centering: grand_mean` removes that dependence and gives other results ([Configuration](Configuration#centering)).

## The table

- **Small proteins are not tested.** A protein with fewer than `min_peptides` peptides (default 4) is left out, with a warning.
- **A protein group is one protein.** A semicolon-separated group is reduced to one accession ([Input table](Input-Table#protein-groups)); a peptide shared between proteins is not resolved.
- **Each sample is scaled by its own spread.** The z-score divides by the standard deviation of the sample's tested peptides. When enough peptides change to move that spread, every other peptide of the sample moves with it, by an amount that depends on its own intensity.

The last point is easiest to see in a small table, where one protein is a large part of the whole. Save this as `whole.py`: it lets all six peptides of `PROT_A` rise by the same amount. No peptide of the protein then changes differently from its siblings, so none should be called.

<!-- file: whole.py -->
```python
import warnings

import polars as pl

from proteoforge import Config, discover

warnings.simplefilter("ignore")
table = pl.read_csv("peptides.csv")
rise = pl.col("peptide_id").is_in(["A1", "A3", "A4", "A6"]) & pl.col("sample_id").str.starts_with("treat_")
whole = table.with_columns(
    intensity=pl.when(rise).then(pl.col("intensity") + 1.0).otherwise(pl.col("intensity"))
)
result = discover(whole, Config.from_yaml_path("config.yaml"))

changes = (
    result.dataset.peptides.filter((pl.col("protein_id") == "PROT_A") & (pl.col("condition") == "treated"))
    .group_by("peptide_id")
    .agg(pl.col("intensity_normalized").mean())
    .sort("peptide_id")
)
print("normalized change:", " ".join(f"{peptide} {value:+.2f}" for peptide, value in changes.iter_rows()))
called = result.peptides.filter((pl.col("protein_id") == "PROT_A") & pl.col("is_discordant"))
print("called in PROT_A:", called["peptide_id"].to_list())
```

```console
$ python whole.py
normalized change: A1 +0.29 A2 +0.50 A3 +0.58 A4 +0.46 A5 +0.45 A6 +0.20
called in PROT_A: ['A6']
```

Every peptide of `PROT_A` rose by about 1, yet their normalized changes run from 0.20 to 0.58, and `A6` is called. Six of the 15 tested peptides changed, the spread of the treated samples grew with them, and the most intense peptide of the protein, `A6`, lost the most against its siblings. It takes a change in a large share of a table's peptides to do this: in a table of thousands of peptides, one protein hardly moves a sample's spread.

The less noise a table has, the smaller the shift that is called. A hand-made table whose replicates are identical has no noise at all, and under the default model every shift of this kind is called there. A table for trying ProteoForge out needs noise in its replicates, as the Quick start's has.

## The software

- **The table is held in memory.** A file is read lazily and only the needed columns are loaded, but the table of the configured samples has to fit.
- **Tested platforms:** Linux on x86-64 and arm64, and macOS on arm64. Windows is not tested.
- **Before 1.0,** a version may change the API, the command line, and the result files. The [changelog](https://github.com/eneskemalergin/ProteoForge/blob/main/CHANGELOG.md) lists the changes of each version.

## Where next

- [Differences from the article](Differences-from-the-Article): where the package and the published description part ways.
- [Discordance](Discordance): the test, its normalization, and its two models.
