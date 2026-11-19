# Results

A run leaves one folder with eight files: three tables, each in two formats, and two files that say how the tables were made.

- **`peptides.parquet`** and **`peptides.tsv`**: one row per tested peptide.
- **`proteins.parquet`** and **`proteins.tsv`**: one row per tested protein.
- **`profiles.parquet`** and **`profiles.tsv`**: one row per tested peptide and condition.
- **`config.yaml`**: the configuration of the run, defaults included.
- **`run.json`**: the versions, the input file, the scope, and the counts.

The Parquet and the TSV file of a table hold the same rows and columns. Parquet keeps the column types; TSV is plain text. `save_results()` and `result.save()` in Python write the same folder as the command.

The examples start in the folder that the [Quick start](Quick-Start) leaves, and read its `results` folder.

## The peptide table

One row per peptide that was tested, sorted by protein and peptide. Peptides of proteins that were left out are not in it.

- **`protein_id`** (text): the protein, after a protein group was reduced.
- **`peptide_id`** (text): the peptide.
- **`raw_p_value`** (float): the p-value of the discordance test.
- **`within_p_value`** (float): the p-value after the correction within the protein.
- **`adjusted_p_value`** (float): the p-value after the correction across proteins.
- **`is_discordant`** (boolean): whether `adjusted_p_value` is at or below `fdr`.
- **`fit_status`** (text): `ok`, or why the fit gave no p-value.
- **`cluster_id`** (integer): the peptide's cluster within its protein, counted from 1.
- **`dpf_id`** (integer): 0 for the canonical proteoform, 1 and up for a dPF, -1 for a discordant peptide on its own.

[Discordance](Discordance) explains the three p-values and `fit_status`; [Clusters and dPFs](Clusters-and-dPFs) explains the last two columns. After these nine come the columns of your table that have one value per peptide ([Input table](Input-Table#a-matrix-with-more-columns)).

## The protein table

One row per tested protein, sorted by protein.

- **`protein_id`** (text): the protein.
- **`n_peptides`** (integer): its tested peptides.
- **`n_discordant`** (integer): its discordant peptides.
- **`n_clusters`** (integer): its clusters, whether or not they are dPFs.
- **`n_dpf`** (integer): its dPFs, the ones numbered 1 and up.
- **`n_singletons`** (integer): its peptides with `dpf_id` -1.
- **`is_differential`** (boolean): whether any of its peptides has a `dpf_id` other than 0.

After these seven come the columns of your table that have one value per protein.

`is_differential` is true exactly when the protein has a discordant peptide. The two counts beside it say of which kind: `PROT_A` has a dPF, `PROT_B` a single peptide.

```console
$ cut -f 1,3,5,6,7 results/proteins.tsv | column -t
protein_id  n_discordant  n_dpf  n_singletons  is_differential
PROT_A      2             1      0             true
PROT_B      1             0      1             true
PROT_C      0             0      0             false
```

## The profile table

A call says that a peptide changed differently from its siblings, not which way or by how much. The profile table says that: where each tested peptide stands in each condition.

- **`protein_id`** and **`peptide_id`** (text): the peptide.
- **`condition`** (text): one of the conditions of the config. The rows of a peptide follow the order of the run, the control first.
- **`median_log2`** (float): the median log2 intensity of the peptide over the samples of the condition, as read, before it was normalized.
- **`median_normalized`** (float): the median of `intensity_normalized` over the same samples. This is the profile that the clustering compares ([Clusters and dPFs](Clusters-and-dPFs#peptides-that-look-alike)) and that the figures draw.

The difference of two `median_log2` values is a log2 fold change. Save this as `change.py`: it puts each peptide's change from control to treated beside its call.

<!-- file: change.py -->
```python
import polars as pl

profiles = pl.read_parquet("results/profiles.parquet")
peptides = pl.read_parquet("results/peptides.parquet")
changes = (
    profiles.pivot(on="condition", index=["protein_id", "peptide_id"], values="median_log2")
    .with_columns(change=(pl.col("treated") - pl.col("control")).round(2))
    .join(peptides.select("protein_id", "peptide_id", "is_discordant"), on=["protein_id", "peptide_id"])
    .filter(pl.col("protein_id").is_in(["PROT_A", "PROT_B"]))
    .select("peptide_id", "change", "is_discordant")
)
print(changes.write_csv(separator="\t"), end="")
```

```console
$ python change.py | column -t
peptide_id  change  is_discordant
A1          -0.07   false
A2          1.01    true
A3          -0.04   false
A4          0.13    false
A5          0.87    true
A6          -0.11   false
B1          -0.23   false
B2          0.01    false
B3          -1.85   true
B4          0.06    false
B5          0.02    false
```

`A2` and `A5` rose by 1.01 and 0.87, about a doubling, and `B3` fell by 1.85. No other peptide of the two proteins moved by more than 0.23.

## Reading the tables from code

The tables load with any Parquet reader, and `read_results(folder)` reads the three of them, `config.yaml`, and `run.json` back in one call, for code and for the figures ([Figures](Figures#from-a-results-folder)). Save this as `read.py`: it lists the peptides outside the canonical proteoform, with the protein-level counts beside them.

<!-- file: read.py -->
```python
import polars as pl

peptides = pl.read_parquet("results/peptides.parquet")
proteins = pl.read_parquet("results/proteins.parquet")

changed = peptides.filter(pl.col("dpf_id") != 0).join(
    proteins.select("protein_id", "n_peptides", "n_dpf", "n_singletons"),
    on="protein_id",
)
print(changed.drop("raw_p_value", "within_p_value", "adjusted_p_value").write_csv(separator="\t"), end="")
```

```console
$ python read.py | column -t
protein_id  peptide_id  is_discordant  fit_status  cluster_id  dpf_id  n_peptides  n_dpf  n_singletons
PROT_A      A2          true           ok          1           1       6           1      0
PROT_A      A5          true           ok          1           1       6           1      0
PROT_B      B3          true           ok          1           -1      5           0      1
```

Select columns by name, not by position: a table with carried columns has more of them, and an added column does not change `format_version`.

## run.json

The record of the run, as one JSON object. Values that depend on the machine and the moment are shown as `[..]`:

```console
$ cat results/run.json
{
  "format_version": 1,
  "proteoforge_version": "[..]",
  "dependencies": {
    "python": "[..]",
    "numpy": "[..]",
    "polars": "[..]",
    "numba": "[..]"
  },
  "input": {
    "file": "peptides.csv",
    "sha256": "[..]"
  },
  "settings": {
    "input_is_log2": true,
    "min_peptides": 4,
    "model": "rlm",
    "centering": "control",
    "wls_biological_weight": 0.5,
    "correction_within": "bonferroni",
    "correction_global": "fdr_bh",
    "fdr": 0.001,
    "cut": "hybrid_outlier",
    "hybrid_outlier_threshold": 0.05,
    "fixed_n_clusters": 2,
    "cluster_min_clusters": 1,
    "cluster_max_clusters": null,
    "cluster_min_peptides": 2,
    "linkage": "ward"
  },
  "prepare": {
    "samples_used": [
      "ctrl_1",
      "ctrl_2",
      "ctrl_3",
      "treat_1",
      "treat_2",
      "treat_3"
    ],
    "samples_dropped": [],
    "proteins_dropped": {
      "PROT_D": 3
    },
    "columns_carried": {
      "peptides": [],
      "proteins": []
    },
    "columns_left_out": {}
  },
  "mapping": {
    "n_proteins": 3,
    "n_peptides": 15,
    "n_discordant_peptides": 3,
    "n_differential_proteins": 2,
    "n_dpfs": 1,
    "n_singletons": 1
  },
  "fit_status": {
    "ok": 15
  },
  "run": {
    "written_at": "[..]",
    "n_jobs_effective": [..]
  }
}
```

- **`format_version`** is the version of the folder's layout. It rises only when a file, a column, or a key is removed or changes meaning. Additions keep it, so read keys and columns by name and ignore the ones you do not know.
- **`input`** names the file and gives its sha256. It is `null` when the data came from a frame in Python.
- **`settings`** repeats every setting of the analysis, the defaults included. The design, the names of the input columns, and `n_jobs` are in `config.yaml` only.
- **`prepare`** is the scope: the samples that were used and dropped, every dropped protein with its peptide count, and the extra columns that were carried or left out, with the reason.
- **`mapping`** counts the results, and **`fit_status`** counts the peptides under each fit status.
- **`run`** holds what differs between two runs of the same analysis: the time of writing, and `n_jobs_effective`, the size of the worker pool the fit asked for, or 1 when it ran without workers.

## Running the same analysis again

`config.yaml` in the folder is a complete config: every setting is written out, the defaults included. Loading it gives back the configuration of the run, and a run with it reproduces the tables byte for byte, given the same input and the same versions of ProteoForge and its dependencies:

```console
$ proteoforge run peptides.csv --config results/config.yaml --out again 2> /dev/null
Wrote again: 3 proteins, 15 peptides, 3 discordant peptides.
$ cmp results/peptides.parquet again/peptides.parquet && cmp results/proteins.tsv again/proteins.tsv && echo same
same
```

## A folder is one finished run

The files are written to a hidden folder inside the results folder, named `.saving-` and a random suffix, and then moved into place, `run.json` last. When earlier results are replaced, their `run.json` is removed before the first move. A folder with a `run.json` therefore always holds one complete run.

A save that is killed while it writes leaves the hidden folder behind, and the files the folder held before as they were. One that is killed while it moves the files leaves a folder without `run.json`. A folder that holds files and no `run.json` is refused, so empty it before saving there again.

## Where next

- [Figures](Figures): one protein of the result as two figures.
- [Limits](Limits): how far a call and a dPF can be trusted.
