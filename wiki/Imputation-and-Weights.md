# Imputation and weights

A peptide that was not detected in a sample leaves a hole in the matrix, and ProteoForge does not fill holes. It needs a number for every peptide in every sample, because each peptide is compared with its sibling peptides sample by sample, and it rejects a table with a gap ([Input table](Input-Table#what-is-rejected)). Imputation is yours to choose and to do before the run.

What ProteoForge has is two models that treat an imputed table differently, and `model` in the config picks one:

- **`rlm`** (the default) needs nothing from you, and is not told which values were imputed. The robust fit gives less weight to any value that sits far from it, measured or imputed.
- **`wls`** takes your word for which values were imputed, and weights each value by where it came from.

The examples start in the folder that the [Quick start](Quick-Start) leaves.

## Saying which values were imputed

The provenance of a value is two yes-or-no answers, each a column of its own:

- **`is_real`** is true when the value was measured.
- **`is_complete_missing`** is true when the peptide was missing from every sample of that condition.

Each column holds true or false on every row: as Boolean values, as the numbers 1 and 0, or as the text `true` and `false` in any letter case. Anything else stops the run under either model. A row without a value stops it under `wls`, the model that reads the columns.

Both come from the table as it was before imputation. Suppose `B3` was not detected in any treated sample, so that its three low values there were imputed, and one value of `A4` was missing in `ctrl_2` and filled in. Save this as `mark.py`: it rebuilds the table before imputation, derives the two columns from its holes, and attaches them to the imputed table.

<!-- file: mark.py -->
```python
import polars as pl

keys = ["protein_id", "peptide_id", "sample_id"]
imputed = pl.read_csv("peptides.csv")
condition = pl.col("sample_id").str.split("_").list.first()

# The table before imputation: four values were not measured.
gone = ((pl.col("peptide_id") == "B3") & (condition == "treat")) | (
    (pl.col("peptide_id") == "A4") & (pl.col("sample_id") == "ctrl_2")
)
measured = imputed.with_columns(
    intensity=pl.when(gone).then(None).otherwise(pl.col("intensity"))
)

missing = pl.col("intensity").is_null()
provenance = measured.select(
    *keys,
    is_real=~missing,
    is_complete_missing=missing.all().over("protein_id", "peptide_id", condition),
)
provenance.write_csv("provenance.csv")
imputed.join(provenance, on=keys).write_csv("marked.csv")
```

```console
$ python mark.py
$ grep -E 'peptide_id|,false,' provenance.csv
protein_id,peptide_id,sample_id,is_real,is_complete_missing
PROT_A,A4,ctrl_2,false,false
PROT_B,B3,treat_1,false,true
PROT_B,B3,treat_2,false,true
PROT_B,B3,treat_3,false,true
```

The three `B3` rows are imputed for a whole condition; the `A4` row is a single filled value.

## What WLS does with it

Each value gets one of three weights in the weighted fit:

| Value                  | Weight | Set by                  |
| ---------------------- | -----: | ----------------------- |
| measured               |      1 | fixed                   |
| condition-wide imputed |    0.5 | `wls_biological_weight` |
| sparsely imputed       |  1e-05 | fixed                   |

A value with `is_real` true is measured, whatever the other column says. An imputed value is condition-wide imputed when `is_complete_missing` is true, and sparsely imputed otherwise: it was filled in among measured replicates. A sparsely imputed value all but leaves the fit. A condition-wide imputed value keeps half its weight by default: the article behind ProteoForge gives the reason that a peptide absent from every replicate of a condition may be absent for a biological reason, such as a cleavage or a modification (Supplementary Note 1 of [Ergin et al. 2026](https://doi.org/10.1021/acs.jproteome.5c01235), which also calls the three weights a heuristic).

WLS refuses to run without provenance, and runs with it:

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
$ proteoforge run peptides.csv --config wls.yaml --out wls
proteoforge: error: model='wls' requires a weight column or both is_real and is_complete_missing for mask-derived weights. Attach provenance before prepare().
$ proteoforge run marked.csv --config wls.yaml --out wls 2> /dev/null
Wrote wls: 3 proteins, 15 peptides, 1 discordant peptides.
$ awk -F '\t' '$2 ~ /A2|A5|B3/ { printf "%s %.1e %s\n", $2, $5, $6 }' wls/peptides.tsv
A2 1.2e-01 false
A5 1.8e-01 false
B3 2.3e-14 true
```

`B3` is still called, although every one of its treated values is imputed. Half weight is still weight: the test calls a peptide that was filled in low for a whole condition as it would call one that was measured low. The call rests on the gap between measured control values and imputed treated ones, and whether the peptide was absent or missed is not in the table.

`A2` and `A5` are no longer called. That is the model, not the weights: the same happens when every value is marked as measured. [Discordance](Discordance#rlm-or-wls) shows why two peptides that change together hide each other under least squares.

## A weight column of your own

A numeric column named `weight` replaces the two masks. When the table has one, WLS uses it as it is and ignores `is_real`, `is_complete_missing`, and `wls_biological_weight`. A larger weight means the value counts more; the scale is yours. A weight of zero takes the value out of the fit.

Every row needs a weight, and it has to be a finite number of zero or more. Here the first row of the table gets a negative one:

```console
$ awk -F , 'NR == 1 { print $0 ",weight"; next } { print $0 (NR == 2 ? ",-1" : ",1") }' peptides.csv > negative.csv
$ proteoforge run negative.csv --config wls.yaml --out negative
proteoforge: error: Column 'weight' has 1 value(s) that are missing, not finite, or negative. Under model='wls' every row needs a weight of zero or more.
```

## Under RLM

The provenance columns are accepted and not used, so a row without a value in one of them is no obstacle. On `marked.csv` the default model gives the three calls of the Quick start:

```console
$ proteoforge run marked.csv --config config.yaml --out rlm 2> /dev/null
Wrote rlm: 3 proteins, 15 peptides, 3 discordant peptides.
$ awk -F '\t' '$2 ~ /A2|A5|B3/ { printf "%s %.1e %s\n", $2, $5, $6 }' rlm/peptides.tsv
A2 3.1e-20 true
A5 2.0e-17 true
B3 1.1e-78 true
```

## In Python

The columns can be in the peptide table, as above, or in a table of their own that is passed as `provenance`, and not in both: a provenance table with a column that the peptide table already has is rejected. The separate table is a Polars `DataFrame`, with the same rules for its values. It needs the three key columns under ProteoForge's own names, `protein_id`, `peptide_id`, and `sample_id`, one row for each peptide and sample, and for WLS either the two masks or `weight`. `read_provenance()` reads the key columns of a CSV or TSV file as text, as for the peptide table. Save this as `separate.py`:

<!-- file: separate.py -->
```python
from proteoforge import Config, discover, read_provenance

config = Config.from_yaml_path("wls.yaml")
result = discover("peptides.csv", config, provenance=read_provenance("provenance.csv"))
print(result.discordance.n_discordant, "discordant peptide")
```

```console
$ python separate.py 2> /dev/null
1 discordant peptide
```

The command line has no option for a separate provenance file, so there the columns go into the peptide table. If the peptide table calls them something else, `column_map` maps the three names like any other ([Input table](Input-Table#other-column-names)). It is not applied to a separate provenance table.

## Where next

- [From search output](From-Search-Output): a search engine's report taken to an input table, with its gaps marked and filled.
- [Discordance](Discordance): how the two models test a peptide, and what a weight does in the fit.
- [Limits](Limits): what imputation means for a call.
