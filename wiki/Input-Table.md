# Input table

ProteoForge reads one table: a row for every peptide in every sample, holding the intensity measured there. Everything else it needs, which samples belong to which condition, comes from the [configuration](Configuration).

| Column       | Holds                 | Read as |
| ------------ | --------------------- | ------- |
| `protein_id` | the peptide's protein | text    |
| `peptide_id` | the peptide           | text    |
| `sample_id`  | the sample            | text    |
| `intensity`  | the quantity measured | float64 |

The three ID columns may be of any type in the file, and the intensity of any numeric type. One row is one `(protein_id, peptide_id, sample_id)`, and no two rows may share all three. The intensity is a raw value unless the config says `input_is_log2: true`. A raw intensity must be above zero, because the first step takes its log2. Only the rows that are used are checked: those of the configured samples and of the proteins that are tested.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/long-table-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/long-table-light.png">
    <img alt="One row of a matrix, peptide A2 of PROT_A with six sample columns, above a long table of six rows with the columns protein_id, peptide_id, sample_id, and intensity. The cell under ctrl_1 becomes the first long row, with ctrl_1 in the sample_id column and 23.32 in the intensity column." src="assets/long-table-light.png">
  </picture>
</p>
<p align="center"><sub><b>Figure 1.</b> A matrix has one row per peptide and a column per sample. The long table has a row for every cell: the two IDs are repeated, the name of the sample column moves into <code>sample_id</code>, and the cell's value into <code>intensity</code>.</sub></p>

The examples below start in the folder of the [Quick start](Quick-Start), with its `matrix.csv`, `peptides.csv`, and `config.yaml`.

## A matrix with more columns

A real matrix carries annotation next to the intensities: a gene name, a peptide's position, a score. When it is turned into a long table, those columns go into `index` with the two IDs, and only the sample columns are unpivoted. Save this as `annotate.py`; its first lines add two such columns to the example matrix:

<!-- file: annotate.py -->
```python
import polars as pl

matrix = pl.read_csv("matrix.csv").with_columns(
    gene=pl.col("protein_id").str.replace("PROT_", "GENE_"),
    start=pl.int_range(pl.len()) * 12 + 5,
)
samples = [name for name in matrix.columns if name.startswith(("ctrl_", "treat_"))]
peptides = matrix.unpivot(
    on=samples,
    index=["protein_id", "peptide_id", "gene", "start"],
    variable_name="sample_id",
    value_name="intensity",
)
peptides.write_csv("annotated.csv")
```

```console
$ python annotate.py
$ head -n 3 annotated.csv
protein_id,peptide_id,gene,start,sample_id,intensity
PROT_A,A1,GENE_A,5,ctrl_1,25.97
PROT_A,A2,GENE_A,17,ctrl_1,23.32
$ proteoforge run annotated.csv --config config.yaml --out annotated
proteoforge: warning: Dropped 1 protein(s) with fewer than 4 peptides; 3 protein(s) remain. Examples: ['PROT_D']. PreparedDataset.dropped_proteins lists all of them.
Wrote annotated: 3 proteins, 15 peptides, 3 discordant peptides.
$ head -n 2 annotated/proteins.tsv | cut -f 1,2,7,8
protein_id	n_peptides	is_differential	gene
PROT_A	6	true	GENE_A
$ head -n 2 annotated/peptides.tsv | cut -f 1,2,9,10
protein_id	peptide_id	dpf_id	start
PROT_A	A1	0	5
```

Both columns came through, each at its own level. A column with one value per protein, such as `gene`, is carried into the protein table. A column with one value per peptide, such as `start`, is carried into the peptide table. A column that varies between the samples of one peptide, such as a per-sample score, belongs to neither table: it is left out, and a warning names it.

Three kinds of column never ride along:

- A column named `condition` is ignored. The conditions come from the config.
- A column with the name of a result column, such as `dpf_id` or `cluster_id`, stops the run: carried columns go into the result tables, and a table cannot hold two columns of one name.
- The provenance columns `is_real`, `is_complete_missing`, and `weight` are read as provenance ([Imputation and weights](Imputation-and-Weights)).

## Other column names

A table does not have to use the four names. `column_map` in the config says what each one is called in the file. Here the same long table gets the header `Protein,Peptide,Run,Abundance`, and `mapped.yaml` maps it:

<!-- file: mapped.yaml -->
```yaml
control_condition: control
conditions:
  control: [ctrl_1, ctrl_2, ctrl_3]
  treated: [treat_1, treat_2, treat_3]
input_is_log2: true
column_map:
  protein_id: Protein
  peptide_id: Peptide
  sample_id: Run
  intensity: Abundance
```

```console
$ sed '1s/.*/Protein,Peptide,Run,Abundance/' peptides.csv > renamed.csv
$ proteoforge run renamed.csv --config mapped.yaml --out mapped 2> /dev/null
Wrote mapped: 3 proteins, 15 peptides, 3 discordant peptides.
$ head -n 1 mapped/peptides.tsv | cut -f 1,2
protein_id	peptide_id
```

The result tables use ProteoForge's names whatever the file called them. A key of `column_map` that is not one of ProteoForge's column names is rejected with the list of valid keys, and a name it gives that is not a column of the file stops the run: a misspelt `Abundnce` would otherwise leave a column that happens to be called `intensity` to be read in its place.

## Protein groups

A search engine reports a peptide shared between proteins under a group such as `A0A075B6K5;Q12345`. ProteoForge reduces a semicolon-separated group to one accession: the first one with six characters, the length of a classic UniProt accession, and when none has six, the first. `A0A075B6K5;Q12345` becomes `Q12345`. Spaces around an accession are ignored and an empty one is skipped, so `;Q12345` becomes `Q12345` too, and a group of separators alone counts as a row without a protein ID. The peptides of two groups that reduce to the same accession are then tested together as one protein.

## Files and frames

The command line and `discover()` take a file path. The extension decides how it is read: `.parquet`, `.csv` (comma-separated), or `.tsv` (tab-separated). A `.txt` file is read as tab-separated too. In a CSV or TSV file the three ID columns are read as text, so a sample called `007` keeps its zeros.

In Python, `discover()` and `prepare()` also take a table that is already in memory, a Polars `DataFrame` or `LazyFrame`. A pandas frame converts with `polars.from_pandas()`; passed as it is, it is rejected like any other object.

A file that does not exist, has another extension, or cannot be read stops the run with `Peptide file not found`, `Unsupported peptide file extension`, or `Cannot read peptide file`. A file of zero bytes is one that cannot be read. In Python these arrive in a `ProteoForgeIOError`.

## Raw or log2

`input_is_log2` in the config says which scale the intensities are on, and nothing in a table of numbers says it for certain. Each mistake runs without an error: log2 values read as raw are log-transformed a second time, and raw values read as log2 are used as they are. Both change every p-value, so the values that are used are checked against the setting, and a table that contradicts it gets a warning.

The Quick start's values are log2. Run them with a config that leaves the setting out:

<!-- file: raw.yaml -->
```yaml
control_condition: control
conditions:
  control: [ctrl_1, ctrl_2, ctrl_3]
  treated: [treat_1, treat_2, treat_3]
```

```console
$ proteoforge run peptides.csv --config raw.yaml --out raw
proteoforge: warning: Dropped 1 protein(s) with fewer than 4 peptides; 3 protein(s) remain. Examples: ['PROT_D']. PreparedDataset.dropped_proteins lists all of them.
proteoforge: warning: Every intensity lies between 21.61 and 26.48, the range of log2 values, but input_is_log2 is false, so they are log-transformed again. Set input_is_log2 to true if they are already log2.
Wrote raw: 3 proteins, 15 peptides, 3 discordant peptides.
```

- **Read as raw, though log2:** every value lies between 1 and 50.
- **Read as log2, though raw:** a value is above 100, where no log2 intensity lies.

In Python the warning is a `ProteoForgeInputWarning`. The run goes on either way, so read the warning and set `input_is_log2` before you use the result.

## What is rejected

A table that breaks a rule stops the run before anything is computed. The command prints one `proteoforge: error:` line and exits with status 1; in Python the same text arrives in a `ProteoForgeValidationError`.

A table that was not imputed is rejected for its missing values. Here one row is removed from the example table, then one intensity is emptied:

```console
$ grep -v '^PROT_A,A1,ctrl_1,' peptides.csv > gap.csv
$ proteoforge run gap.csv --config config.yaml --out gap
proteoforge: error: 1 peptide(s) have no row for at least one of the 6 configured samples. Examples: ['PROT_A/A1 (5 of 6)']. Every peptide needs an intensity in every sample: impute missing values before running ProteoForge.
$ echo $?
1
$ sed 's/^PROT_A,A1,ctrl_1,.*/PROT_A,A1,ctrl_1,/' peptides.csv > empty.csv
$ proteoforge run empty.csv --config config.yaml --out empty
proteoforge: error: Column 'intensity' contains 1 null or non-finite value(s). Impute missing values before running ProteoForge.
```

A peptide without a row for one of the configured samples and a row without a number are the same thing to the method, a missing value, and neither is filled in for you. A NaN or an infinite intensity counts as a row without a number.

The other reasons, each with the words its message starts with:

- A required column is absent: `Peptide table missing required columns`.
- The table has a header and no rows: `Peptide table is empty`.
- A row has no protein, peptide, or sample ID: `Column 'peptide_id' has 1 row(s) without a value`, with the name of the column that lacks it. An empty ID, or one of spaces only, counts as none.
- The intensity column holds text: `Column 'intensity' must be numeric`.
- Two rows share protein, peptide, and sample: `Duplicate peptide keys found`.
- An intensity that is used is zero or negative and `input_is_log2` is false: `Non-positive intensity values found`.
- A sample has the same intensity for every tested peptide: `Sample(s) ['ctrl_1'] have zero standard deviation`.
- The config names a sample that the table does not have: `Config lists 1 sample(s) missing from the peptide table`.
- `column_map` gives a column a name that another column of the table already has: `column_map maps 'Run' to 'sample_id', but the table already has a column named 'sample_id'`.
- `column_map` names a column that the file does not have: `column_map maps 'Abundnce' to 'intensity', but the file renamed.csv has no column 'Abundnce'`.
- An extra column has the name of a result column: `Input column(s) ['dpf_id'] have the name of a result column`.
- A provenance column holds a value it cannot hold: `Column 'is_real' must hold true or false`, or `Column 'weight' must be numeric` ([Imputation and weights](Imputation-and-Weights#saying-which-values-were-imputed)).
- No protein has enough peptides to be tested: `No protein has at least 4 peptides`.

## What is left out, with a warning

Three things are dropped without stopping the run, and each is named in a warning:

- **Samples that the config does not list.** Only the samples under `conditions` are used; every other sample of the table is dropped. The warning starts `Dropping 1 sample(s) not listed in config.conditions`.
- **Proteins with fewer than `min_peptides` peptides** (default 4). They are removed before anything is normalized, so they are in no result table, and their peptides are not counted when p-values are corrected. The warning starts `Dropped 1 protein(s) with fewer than 4 peptides`, as in the Quick start. In Python, `result.dataset.dropped_proteins` lists every one with its peptide count, and `run.json` in the results folder holds the same list.
- **Extra columns that cannot be carried:** one with more than one value within a peptide, or one of a nested or binary type. A null counts as a value, so a column that is filled on some rows of a peptide and empty on others is left out too.

## Where next

- [Imputation and weights](Imputation-and-Weights): why a missing value is rejected, and how to tell ProteoForge which values were imputed.
- [From search output](From-Search-Output): from a report with precursors and gaps to a table that passes these rules.
- [Configuration](Configuration): `column_map`, `min_peptides`, and every other setting.
- [Results](Results): where the carried columns end up.
