# Discordance

Did this peptide change between the conditions the way the rest of its protein did? That is the one question ProteoForge tests, once for every peptide. A peptide for which the answer is no, beyond what noise explains, is called discordant. It is the starting point of every differential proteoform.

The question is relative. When all peptides of a protein change by the same amount, every peptide did what its siblings did, and that is no discordance. A peptide that stays flat while its siblings double is discordant.

The examples start in the folder that the [Quick start](Quick-Start) leaves, and read its `results` folder.

## What the test sees

The test does not see raw intensities. `prepare()` first puts every sample and every peptide on a common footing, in three steps:

1. **log2**, unless the config says `input_is_log2: true`.
2. **A z-score per sample.** Within each sample, the mean over all tested peptides is subtracted and the result is divided by their standard deviation (the sample form, with $`n - 1`$). Every sample then has a mean of zero and a standard deviation of one.
3. **A center per peptide.** With `centering: control`, the default, the mean of the peptide's control samples is subtracted, so the control values of every peptide average zero and its other values read as change from control. With `centering: grand_mean`, the mean of the peptide's condition means is subtracted instead ([Configuration](Configuration#centering)).

The result is the column `intensity_normalized`. Save this as `profiles.py` to see it for `PROT_A`, as one mean per peptide and condition:

<!-- file: profiles.py -->
```python
import polars as pl

from proteoforge import Config, discover

result = discover("peptides.csv", Config.from_yaml_path("config.yaml"))
means = (
    result.dataset.peptides.filter(pl.col("protein_id") == "PROT_A")
    .group_by("peptide_id", "condition")
    .agg(pl.col("intensity_normalized").mean())
    .sort("peptide_id", "condition")
)
for peptide, condition, value in means.iter_rows():
    print(peptide, condition, f"{round(value, 2) + 0.0:+.2f}")
```

```console
$ python profiles.py 2> /dev/null
A1 control +0.00
A1 treated +0.03
A2 control +0.00
A2 treated +0.69
A3 control +0.00
A3 treated -0.02
A4 control +0.00
A4 treated +0.09
A5 control +0.00
A5 treated +0.66
A6 control +0.00
A6 treated -0.03
```

`A2` and `A5` rise by about 0.7, in units of one sample's standard deviation; the other four stay within 0.1 of zero. That gap is what the test measures.

The z-score runs over the tested peptides, so in a table as small as this one a few changed values can shift a whole sample. The three changes of the example are balanced against that: two rises of 1 and one fall of 2 cancel in the mean of every treated sample, and they move its standard deviation by at most 1.5 percent. In a table of thousands of peptides, a handful of changed peptides hardly moves either. [Limits](Limits#the-table) runs the example without that balance.

## One peptide against its siblings

For a target peptide $`t`$, the model is fit to all rows of its protein, every peptide in every sample:

```math
y_{ps} = \mu + \alpha_{c(s)} + \beta \, [p = t] + \gamma_{c(s)} \, [p = t] + \varepsilon_{ps}
```

Here $`y_{ps}`$ is the normalized intensity of peptide $`p`$ in sample $`s`$, $`c(s)`$ is the condition of that sample, and $`[p = t]`$ is 1 on the target's rows and 0 on its siblings'. The terms $`\alpha`$ and $`\gamma`$ are zero for the control condition.

- $`\mu + \alpha_c`$ is the level of the siblings, taken together, in condition $`c`$.
- $`\beta`$ lets the target sit at its own level.
- $`\gamma_c`$ is the target's extra change in condition $`c`$, beyond the change of its siblings. It is the interaction of peptide and condition.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/target-and-siblings-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/target-and-siblings-light.png">
    <img alt="The six peptides of PROT_A from control to treated. The target A2 rises to 0.69. Four siblings stay near zero, and a fifth, A5, rises to 0.66. A bracket from 0.05, the change the robust fit gives the siblings, up to A2 marks the interaction." src="assets/target-and-siblings-light.png">
  </picture>
</p>
<p align="center"><sub><b>Figure 1.</b> The fit with <code>A2</code> as the target, on the means printed above. The interaction is how far the target moved beyond the change its siblings share; the bracket shows it as the robust fit estimates it, 0.64 above a shared change of 0.05. One sibling, <code>A5</code>, rises too and does not fit that shared change.</sub></p>

The test asks whether every $`\gamma_c`$ is zero. With two conditions that is one number; with $`K`$ conditions it is $`K - 1`$ numbers tested together. The fit is repeated with each peptide of the protein as the target, so a protein of six peptides gets six fits and six p-values.

Because the siblings share one level per condition, they are the reference. The test assumes that most peptides of the protein change alike ([Limits](Limits#when-much-of-a-protein-changes)).

## RLM or WLS

`model` in the config chooses how that model is fit:

- **`rlm`** is a robust linear model with the Huber loss ($`c = 1.345`$). The interaction is tested with a Wald chi-square test, and provenance plays no part in the fit.
- **`wls`** is weighted least squares. The interaction is tested with a Wald F test, and each value has a weight: one that you give, or one derived from its provenance.

The robust fit gives a row less weight the further it lies from the fit, and estimates its noise in a way that a few such rows do not inflate. Weighted least squares uses the weights it is given ([Imputation and weights](Imputation-and-Weights)) and measures the noise from all residuals.

The difference shows on `PROT_A`, where two of six peptides rise together. Under RLM both are called. Under WLS neither is. Here every value gets weight 1, so the weights play no part:

<!-- file: wls.yaml -->
```yaml
control_condition: control
conditions:
  control: [ctrl_1, ctrl_2, ctrl_3]
  treated: [treat_1, treat_2, treat_3]
input_is_log2: true
model: wls
```

```console
$ awk -F , 'NR == 1 { print $0 ",weight"; next } { print $0 ",1" }' peptides.csv > weighted.csv
$ proteoforge run weighted.csv --config wls.yaml --out wls 2> /dev/null
Wrote wls: 3 proteins, 15 peptides, 1 discordant peptides.
$ awk -F '\t' '$2 ~ /A2|A5|B3/ { printf "%s %.1e %s\n", $2, $5, $6 }' wls/peptides.tsv
A2 1.1e-01 false
A5 1.7e-01 false
B3 7.6e-16 true
```

The reason is in the model, and in Figure 1. All siblings share one level, so a sibling that changes on its own does not fit it, and its change ends up in the residuals. When `A2` is the target, `A5` is such a sibling. Least squares counts those residuals as noise and lets `A5` pull the siblings' level up: fitted on these values, it puts the interaction at 0.54. The noise looks larger, the gap smaller, and the test of `A2` loses. The robust fit treats the rows of `A5` as outliers, gives them less weight, and puts the interaction at 0.64.

Take the rise of `A5` away and WLS calls `A2`. Save this as `flat.py`:

<!-- file: flat.py -->
```python
import polars as pl

rise = (pl.col("peptide_id") == "A5") & pl.col("sample_id").str.starts_with("treat_")
table = pl.read_csv("weighted.csv").with_columns(
    intensity=pl.when(rise).then(pl.col("intensity") - 1.0).otherwise(pl.col("intensity"))
)
table.write_csv("flat.csv")
```

```console
$ python flat.py
$ proteoforge run flat.csv --config wls.yaml --out flat 2> /dev/null
Wrote flat: 3 proteins, 15 peptides, 2 discordant peptides.
$ awk -F '\t' '$2 ~ /A2|A5|B3/ { printf "%s %.1e %s\n", $2, $5, $6 }' flat/peptides.tsv
A2 3.7e-13 true
A5 1.0e+00 false
B3 8.6e-16 true
```

The two models therefore differ even when no value is imputed. RLM is the default, and it is the model the article behind ProteoForge uses for its benchmarks. [Limits](Limits#false-calls) measures how often each of the two calls a peptide in tables where nothing changed.

## From p-value to call

Each fit gives one raw p-value. Thousands of them need correcting, and ProteoForge corrects in two steps:

1. **Within the protein** (`correction_within`, default `bonferroni`): the raw p-values of one protein's peptides are adjusted as one family. Bonferroni multiplies each by the number of the protein's peptides that have a p-value, which keeps a protein with many peptides from producing calls through the number of tests alone.
2. **Across proteins** (`correction_global`, default `fdr_bh`): the within-protein values of all peptides of all proteins are adjusted as one family, with the Benjamini-Hochberg procedure.

A peptide is discordant when the final value is at or below `fdr` (default 0.001). The three planted peptides, step by step:

```console
$ awk -F '\t' '$6 == "true" { printf "%s raw %.1e within %.1e adjusted %.1e\n", $2, $3, $4, $5 }' results/peptides.tsv
A2 raw 6.8e-22 within 4.1e-21 adjusted 3.1e-20
A5 raw 6.6e-19 within 4.0e-18 adjusted 2.0e-17
B3 raw 1.5e-80 within 7.4e-80 adjusted 1.1e-78
```

`A2` goes from 6.8e-22 to 4.1e-21, times the six peptides of `PROT_A`, and then to 3.1e-20: it is the second smallest of the 15 within-protein values, and Benjamini-Hochberg multiplies the second smallest by 15/2.

Either step can be set to `none`, which leaves it out, or to another method ([Configuration](Configuration#correction)). The article's text describes the second step differently ([Differences from the article](Differences-from-the-Article#the-second-correction-step)).

## When a fit fails

A fit that cannot be completed gives no p-value. The peptide's three p-values are NaN, it is never discordant, and it is left out of both correction families. The column `fit_status` says what happened:

- **`ok`**: the fit and the test completed.
- **`rank_deficient`**, under RLM: the design does not determine the fit. Its columns are not independent, or it has no more rows than columns.
- **`insufficient_df`**, under WLS: the protein has no more rows than the model has parameters.
- **`ill_conditioned`**, under WLS: the equations could not be solved, as when every weight of the protein is zero.
- **`zero_scale`**, under WLS: the residuals are all zero.
- **`zero_robust_scale`**, under RLM: the robust noise estimate is zero.
- **`wald_failed`**: the test statistic is not a finite, non-negative number.

In the Quick start run all 15 peptides are `ok`. The input rules keep a table from `rank_deficient` and `insufficient_df`: every protein has at least two peptides and every condition at least two samples, which gives a design of independent columns and more rows than parameters. A synthetic table without noise in which nothing changes is where the robust fit reports `zero_robust_scale`. `run.json` in the results folder counts the peptides under each status.

## Where next

- [Clusters and dPFs](Clusters-and-dPFs): how discordant peptides become differential proteoforms.
- [Limits](Limits): what a call does not tell you, and when the test cannot work.
- [Configuration](Configuration): `model`, `fdr`, the two correction settings, and `centering`.
