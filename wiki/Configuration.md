# Configuration

Every setting of a run is one key of a YAML file, and only two keys are required: the conditions with their samples, and which condition is the control. The file below is the whole config of the [Quick start](Quick-Start), the two required keys and one setting:

```yaml
control_condition: control
conditions:
  control: [ctrl_1, ctrl_2, ctrl_3]
  treated: [treat_1, treat_2, treat_3]
input_is_log2: true
```

The settings are listed here by what they decide, each with its default. A key that is not on this page is rejected, and so is a value of the wrong type, such as `2.5` where an integer belongs. A typo therefore never falls back to a default without notice ([Running](Running#exit-status)).

## The design

Both are required, and nothing else is.

- **`conditions`** maps each condition to its sample IDs: two or more conditions, each with two or more samples. Only the samples listed here are used, and a sample may belong to one condition only. The conditions keep their order from the file, with the control moved to the front, and that is their order in profiles and figures.
- **`control_condition`** names the reference condition, one of the names under `conditions`. With the default centering every peptide is centered on its values in this condition.

Condition names and sample IDs are read as they are written in the file, so they match the table's text: `01` stays `01`, and `NO` stays `NO` where YAML would read the number 1 and false. A key written twice in one mapping, such as a condition listed twice, stops the run with the line where it is repeated, since YAML would keep the second list and drop the first.

## The table

| Setting         | Default  |
| --------------- | -------- |
| `input_is_log2` | `false`  |
| `min_peptides`  | `4`      |
| `column_map`    | identity |

- **`input_is_log2`**: `true` when the intensities are already log2 values. When `false` they are log-transformed first and must be above zero. Values that look like the other scale get a warning ([Input table](Input-Table#raw-or-log2)).
- **`min_peptides`**: an integer from 2. A protein with fewer peptides is left out of the run, with a warning.
- **`column_map`** gives the names of ProteoForge's columns in your file, for any of `protein_id`, `peptide_id`, `sample_id`, `intensity`, `is_real`, `is_complete_missing`, and `weight` ([Input table](Input-Table#other-column-names)). It also accepts `condition`, a column that is never read.

## The test

| Setting                 | Default      |
| ----------------------- | ------------ |
| `model`                 | `rlm`        |
| `centering`             | `control`    |
| `fdr`                   | `0.001`      |
| `correction_within`     | `bonferroni` |
| `correction_global`     | `fdr_bh`     |
| `wls_biological_weight` | `0.5`        |
| `n_jobs`                | `-1`         |

- **`model`**: `rlm`, the robust model, or `wls`, weighted least squares ([Discordance](Discordance#rlm-or-wls)).
- **`centering`**: `control` or `grand_mean`, described below.
- **`fdr`**: a number above 0 and below 1. A peptide is discordant when its adjusted p-value is at or below it.
- **`correction_within`** and **`correction_global`**: a correction method or `none`, described below.
- **`wls_biological_weight`**: a number above 0 and up to 1. Under `wls`, the weight of a value imputed for a whole condition ([Imputation and weights](Imputation-and-Weights#what-wls-does-with-it)).
- **`n_jobs`**: `-1` or a positive integer, the worker processes of the fit. `-1` picks a number from the machine ([Running](Running#workers)).

### Centering

After the z-score, each peptide is moved so that a chosen level is zero ([Discordance](Discordance#what-the-test-sees)).

- **`control`** subtracts the mean of the peptide's control samples. The results then depend on which condition is named as the control: another choice of control gives other p-values and can give other calls.
- **`grand_mean`** subtracts the mean of the peptide's condition means, so a condition with more samples does not pull the center. It is meant for a design without a natural control, such as a time course. The key `control_condition` is still required, and the results no longer depend on the condition it names: the p-values agree up to rounding in their last digits.

The two are not the same analysis written twice. On the same table they give different p-values, and can give different calls.

### Correction

`correction_within` adjusts the p-values of one protein's peptides, and `correction_global` then adjusts the values of all peptides across proteins ([Discordance](Discordance#from-p-value-to-call)). Each takes one of these:

| Method       | Procedure                      |
| ------------ | ------------------------------ |
| `bonferroni` | Bonferroni                     |
| `holm`       | Holm                           |
| `hochberg`   | Hochberg                       |
| `hommel`     | Hommel                         |
| `fdr_bh`     | Benjamini-Hochberg             |
| `fdr`        | Benjamini-Hochberg             |
| `BY`         | Benjamini-Yekutieli            |
| `qvalue`     | Storey's q-value               |
| `none`       | no correction                  |

`fdr` is a second name for `fdr_bh`. `none` leaves the step out, which gives the two single-step strategies:

- `correction_within: none` adjusts the raw p-values of all peptides once, as one family.
- `correction_global: none` stops after the first step, so `fdr` is applied within each protein and is no longer a rate across the table.

`none` for both is rejected, because raw p-values would then be compared with `fdr`:

<!-- file: none.yaml -->
```yaml
control_condition: control
conditions:
  control: [ctrl_1, ctrl_2, ctrl_3]
  treated: [treat_1, treat_2, treat_3]
correction_within: none
correction_global: none
```

```console
$ proteoforge run peptides.csv --config none.yaml --out none
proteoforge: error: correction_within and correction_global cannot both be 'none': raw p-values would be compared with fdr. Name a method for one of them.
```

## The clustering

| Setting                    | Default          |
| -------------------------- | ---------------- |
| `cut`                      | `hybrid_outlier` |
| `hybrid_outlier_threshold` | `0.05`           |
| `fixed_n_clusters`         | `2`              |
| `cluster_min_clusters`     | `1`              |
| `cluster_max_clusters`     | none             |
| `cluster_min_peptides`     | `2`              |
| `linkage`                  | `ward`           |

- **`cut`**: `hybrid_outlier`, `elbow`, or `fixed_count`, the rule that turns a protein's tree into clusters ([Clusters and dPFs](Clusters-and-dPFs#where-the-tree-is-cut)).
- **`hybrid_outlier_threshold`**: a number from -1 to 1. Under `hybrid_outlier`, when the elbow cut gave two or more clusters, a peptide with a silhouette below it gets a cluster of its own.
- **`fixed_n_clusters`**: an integer from 1. Under `fixed_count`, the number of clusters of a protein. It is raised to `cluster_min_clusters` when that is larger, and a protein never gets more clusters than it has peptides.
- **`cluster_min_clusters`** and **`cluster_max_clusters`**: integers from 1, the second not below the first. They bound the number the elbow rule may choose, and the lower bound also applies to `fixed_count`.
- **`cluster_min_peptides`**: an integer from 1. A protein with fewer peptides than this is not clustered; its peptides form one cluster.
- **`linkage`**: `ward`, the only value.

## In Python

`Config` is a frozen dataclass with these settings as fields. It checks its values when it is made, from a file or from arguments, and raises `ProteoForgeValidationError` for a value that the lists above do not allow.

```python
from proteoforge import Config

config = Config.from_yaml_path("config.yaml")          # from a file
config = Config(                                        # or from arguments
    control_condition="control",
    conditions={"control": ("ctrl_1", "ctrl_2", "ctrl_3"), "treated": ("treat_1", "treat_2", "treat_3")},
    input_is_log2=True,
)
strict = config.replace(fdr=0.0001)                     # a changed copy
text = config.to_yaml()                                 # every setting, defaults included
```

`Config.to_json_schema()` returns a JSON Schema of the file, for editors that check YAML against one. The same schema ships in the package as `proteoforge/schemas/config.schema.json`.

## Where next

- [Running](Running): where the config file goes on the command line and in Python.
- [Results](Results): the `config.yaml` that every run saves.
