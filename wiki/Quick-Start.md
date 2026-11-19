# Quick start

One small table from start to finish: 18 peptides of four proteins in two conditions, with a known answer. Two peptides of `PROT_A` rise together in the treated samples, one peptide of `PROT_B` falls, and the other peptides keep their level. The run should find exactly those three.

The other pages of this wiki use the same table and start in the folder this page leaves.

## 1. The matrix

A peptide matrix has one row per peptide and one column per sample. Save this one as `matrix.csv`. The values are log2 intensities.

<!-- file: matrix.csv -->
```text
protein_id,peptide_id,ctrl_1,ctrl_2,ctrl_3,treat_1,treat_2,treat_3
PROT_A,A1,25.97,26.01,25.91,25.90,25.86,26.10
PROT_A,A2,23.32,23.26,23.30,24.30,24.33,24.31
PROT_A,A3,22.14,22.23,22.22,22.33,22.18,22.13
PROT_A,A4,24.58,24.72,24.66,24.79,24.82,24.67
PROT_A,A5,23.44,23.69,23.70,24.56,24.66,24.52
PROT_A,A6,26.47,26.43,26.42,26.48,26.19,26.32
PROT_B,B1,24.39,24.42,24.26,24.16,24.35,24.14
PROT_B,B2,22.68,22.40,22.58,22.59,22.45,22.59
PROT_B,B3,25.00,24.95,25.16,23.15,23.16,22.90
PROT_B,B4,21.61,21.75,21.65,21.88,21.71,21.65
PROT_B,B5,25.31,25.36,25.49,25.38,25.32,25.47
PROT_C,C1,22.92,22.98,23.17,23.20,22.94,22.93
PROT_C,C2,25.60,25.66,25.41,25.57,25.51,25.43
PROT_C,C3,22.27,22.31,22.39,22.24,22.45,22.55
PROT_C,C4,23.67,23.43,23.66,23.65,23.40,23.55
PROT_D,D1,24.06,24.18,24.17,24.03,24.04,24.18
PROT_D,D2,22.68,22.80,22.62,22.91,22.86,22.68
PROT_D,D3,24.98,25.11,25.20,24.95,25.03,25.11
```

Rows `A2` and `A5` are about 1 higher in the three `treat` columns, a twofold rise, and row `B3` is about 2 lower, a fourfold drop. Every value is present: ProteoForge does not fill in missing values, so a matrix with gaps is imputed before this point ([Imputation and weights](Imputation-and-Weights)).

## 2. From matrix to long table

ProteoForge reads a long table: one row per peptide and sample. A few lines of Polars turn the matrix into one. Save them as `reshape.py`:

<!-- file: reshape.py -->
```python
import polars as pl

matrix = pl.read_csv("matrix.csv")
peptides = matrix.unpivot(
    index=["protein_id", "peptide_id"],
    variable_name="sample_id",
    value_name="intensity",
)
peptides.write_csv("peptides.csv")
```

```console
$ python reshape.py
$ head -n 4 peptides.csv
protein_id,peptide_id,sample_id,intensity
PROT_A,A1,ctrl_1,25.97
PROT_A,A2,ctrl_1,23.32
PROT_A,A3,ctrl_1,22.14
$ wc -l < peptides.csv
109
```

The 18 peptides in 6 samples become 108 rows under one header line. [Input table](Input-Table) lists the columns ProteoForge reads and what it does with any others.

## 3. The design

The config file names the conditions and the samples of each. Save this as `config.yaml`:

<!-- file: config.yaml -->
```yaml
control_condition: control
conditions:
  control: [ctrl_1, ctrl_2, ctrl_3]
  treated: [treat_1, treat_2, treat_3]
input_is_log2: true
```

`input_is_log2` says the values are already on the log2 scale. Without it they would be taken as raw intensities and log-transformed a second time, with a warning that they look like log2. Every other setting keeps its default; [Configuration](Configuration) lists them.

## 4. Run it

```console
$ proteoforge run peptides.csv --config config.yaml --out results
proteoforge: warning: Dropped 1 protein(s) with fewer than 4 peptides; 3 protein(s) remain. Examples: ['PROT_D']. PreparedDataset.dropped_proteins lists all of them.
Wrote results: 3 proteins, 15 peptides, 3 discordant peptides.
$ ls results
config.yaml
peptides.parquet
peptides.tsv
profiles.parquet
profiles.tsv
proteins.parquet
proteins.tsv
run.json
```

The warning is about `PROT_D`. A peptide is tested against the other peptides of its protein, and with three peptides the protein is below the default minimum of four (`min_peptides`), so it is left out and named. The last line counts what was tested and what was found.

## 5. Read the result

`peptides.tsv` has one row per tested peptide. Three of its columns hold p-values; the others are enough to see the outcome:

```console
$ cut -f 1,2,6,8,9 results/peptides.tsv | column -t
protein_id  peptide_id  is_discordant  cluster_id  dpf_id
PROT_A      A1          false          2           0
PROT_A      A2          true           1           1
PROT_A      A3          false          2           0
PROT_A      A4          false          2           0
PROT_A      A5          true           1           1
PROT_A      A6          false          2           0
PROT_B      B1          false          2           0
PROT_B      B2          false          2           0
PROT_B      B3          true           1           -1
PROT_B      B4          false          2           0
PROT_B      B5          false          2           0
PROT_C      C1          false          1           0
PROT_C      C2          false          2           0
PROT_C      C3          false          2           0
PROT_C      C4          false          2           0
```

- **`is_discordant`** is true for `A2`, `A5`, and `B3`, the three planted peptides, and for no other. A discordant peptide changes between the conditions differently from the other peptides of its protein ([Discordance](Discordance)).
- **`cluster_id`** groups the peptides of one protein by the shape of their profiles across the conditions. `A2` and `A5` share cluster 1 of `PROT_A`. Every protein is clustered and the default cut splits it, so `PROT_C` has two clusters although none of its peptides is discordant.
- **`dpf_id`** is the differential proteoform. `A2` and `A5` form `dPF_1`: a cluster of several peptides with a discordant one in it. `B3` is `dPF_-1`: a discordant peptide in a cluster of its own. Every other peptide is `dPF_0`, the canonical proteoform. The rules are on [Clusters and dPFs](Clusters-and-dPFs).

`proteins.tsv` has one row per tested protein:

```console
$ column -t results/proteins.tsv
protein_id  n_peptides  n_discordant  n_clusters  n_dpf  n_singletons  is_differential
PROT_A      6           2             2           1      0             true
PROT_B      5           1             2           0      1             true
PROT_C      4           0             2           0      0             false
```

`PROT_C` has two clusters and no dPF: a cluster becomes a dPF only when a discordant peptide is in it. [Results](Results) explains every file and column of the folder.

## 6. The same run in Python

`discover()` does what the command does and returns the result as an object. Save this as `run.py`:

<!-- file: run.py -->
```python
from proteoforge import Config, discover

config = Config.from_yaml_path("config.yaml")
result = discover("peptides.csv", config)

for row in result.peptides.filter("is_discordant").iter_rows(named=True):
    print(row["peptide_id"], f"{row['adjusted_p_value']:.1e}", f"dPF_{row['dpf_id']}")
result.save("results-python")
```

```console
$ python run.py
[..]run.py:4: ProteoForgeScopeWarning: Dropped 1 protein(s) with fewer than 4 peptides; 3 protein(s) remain. Examples: ['PROT_D']. PreparedDataset.dropped_proteins lists all of them.
  result = discover("peptides.csv", config)
A2 3.1e-20 dPF_1
A5 2.0e-17 dPF_1
B3 1.1e-78 dPF_-1
$ cmp results/peptides.tsv results-python/peptides.tsv && echo same
same
```

The first two lines are the warning about `PROT_D` again, as Python prints a warning: the file and line of the call that caused it (`[..]` stands for your folder), then that line. The two folders hold the same tables. [Running](Running) covers both ways in full, and the four stage functions behind `discover()`.

## Where next

- [Input table](Input-Table): the columns of the long table, other column names, and the reasons a table is rejected.
- [Discordance](Discordance) and [Clusters and dPFs](Clusters-and-dPFs): what the two steps computed for `A2`, `A5`, and `B3`.
- [Figures](Figures): the profiles and the clusters of `PROT_A` as two figures.
- [Limits](Limits): what a call does and does not show, before you rely on one.
