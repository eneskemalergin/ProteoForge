# Running

The command line and Python run the same code: `proteoforge run` loads the config, calls `discover()`, and saves what it returns. The command leaves a folder of files and an exit status. `discover()` returns the result as an object, and `result.save()` writes the same folder.

The examples start in the folder that the [Quick start](Quick-Start) leaves.

## The command

```text
proteoforge run PEPTIDES --config CONFIG --out FOLDER [--overwrite]
```

- **`PEPTIDES`** is the long peptide table, a `.parquet`, `.csv`, or `.tsv` file.
- **`--config`** is the YAML file with the design and the settings.
- **`--out`** is the results folder. It is created when missing.
- **`--overwrite`** replaces the files of an earlier run in that folder.
- **`--help`** shows the usage of `run`; `proteoforge --help` shows the commands.
- **`--version`**, as `proteoforge --version`, shows the installed version.

A run prints one line on standard output when it has written the folder. Warnings go to standard error, one `proteoforge: warning:` line each. When standard error or standard output is a terminal, two progress bars on standard error follow the fit and the clustering. `TQDM_DISABLE=1` in the environment turns them off.

The folder is checked first, before the config and the table are read, so a run into a folder that would be refused costs no time. The Quick start left its results in `results`, and a second run into that folder is refused until it is told to replace them:

```console
$ proteoforge run peptides.csv --config config.yaml --out results
proteoforge: error: results already holds results. Pass overwrite=True, or --overwrite on the command line, to replace them.
$ echo $?
1
$ proteoforge run peptides.csv --config config.yaml --out results --overwrite 2> /dev/null
Wrote results: 3 proteins, 15 peptides, 3 discordant peptides.
```

`--overwrite` replaces the files of the earlier run and leaves any other file in the folder alone. A folder that holds files and no `run.json` is not a results folder, and is refused with or without `--overwrite`.

### Exit status

- **0**: the folder was written.
- **1**: the table, the config, or the folder was rejected, and nothing was written.
- **2**: the command line itself is wrong, such as a missing `--out`.

Status 1 comes with one `proteoforge: error:` line that names the problem. A misspelled setting is a typical one:

<!-- file: typo.yaml -->
```yaml
control_condition: control
conditions:
  control: [ctrl_1, ctrl_2, ctrl_3]
  treated: [treat_1, treat_2, treat_3]
min_peptide: 3
```

```console
$ proteoforge run peptides.csv --config typo.yaml --out typo
proteoforge: error: Config has unknown key(s) ['min_peptide']. Keys: ['centering', 'cluster_max_clusters', 'cluster_min_clusters', 'cluster_min_peptides', 'column_map', 'conditions', 'control_condition', 'correction_global', 'correction_within', 'cut', 'fdr', 'fixed_n_clusters', 'hybrid_outlier_threshold', 'input_is_log2', 'linkage', 'min_peptides', 'model', 'n_jobs', 'wls_biological_weight'].
$ echo $?
1
```

The list in the message is every setting there is. [Input table](Input-Table#what-is-rejected) has the messages for a table that is rejected.

## In Python

```python
from proteoforge import Config, discover

config = Config.from_yaml_path("config.yaml")
result = discover("peptides.csv", config)
```

`discover()` takes a file path, or a Polars `DataFrame` or `LazyFrame`, and returns a `DiscoveryResult`:

- **`result.peptides`**: one row per tested peptide, the table saved as `peptides.tsv`.
- **`result.proteins`**: one row per tested protein, the table saved as `proteins.tsv`.
- **`result.profiles`**: one row per tested peptide and condition, the table saved as `profiles.tsv`.
- **`result.save(folder)`** writes the results folder; `overwrite=True` replaces an earlier one.
- **`result.dataset`**: the prepared table, with `intensity_normalized`.
- **`result.discordance`**: the p-values and calls, before clustering.
- **`result.clusters`**: the cluster of each peptide.
- **`result.mapping`**: the dPF of each peptide.

The three tables are Polars frames with the columns described on [Results](Results). The last four are what the four stages return.

A script needs no `if __name__ == "__main__":` block around the call, and a notebook cell works the same way.

## The four stages

`discover()` is four calls in a row. Calling them yourself lets you stop between two of them, or look at what one returned. Save this as `stages.py`:

<!-- file: stages.py -->
```python
from proteoforge import (
    Config,
    assign_proteoforms,
    prepare_from_parquet,
    run_cluster,
    run_discordance,
    save_results,
)

config = Config.from_yaml_path("config.yaml")

dataset = prepare_from_parquet("peptides.csv", config)
print("prepared:", dataset.n_proteins, "proteins,", dataset.n_peptides, "peptides")

discordance = run_discordance(dataset)
print("tested:", discordance.n_discordant, "discordant peptides")

clusters = run_cluster(dataset, discordance)
print("clustered:", clusters.n_clusters, "clusters")

mapping = assign_proteoforms(dataset, discordance, clusters)
print("assigned:", mapping.n_differential_peptides, "in a dPF,", mapping.n_singletons, "alone")

save_results("stages", dataset, discordance, clusters, mapping)
```

```console
$ python stages.py 2> /dev/null
prepared: 3 proteins, 15 peptides
tested: 3 discordant peptides
clustered: 6 clusters
assigned: 2 in a dPF, 1 alone
$ cmp results/peptides.tsv stages/peptides.tsv && echo same
same
```

1. **`prepare()`** takes a frame, and **`prepare_from_parquet()`** a file path (CSV and TSV too, despite the name). Both check the table against the [input rules](Input-Table), drop what is out of scope, and normalize.
2. **`run_discordance()`** [tests every peptide](Discordance) and corrects the p-values.
3. **`run_cluster()`** [clusters](Clusters-and-dPFs) the peptides of each protein.
4. **`assign_proteoforms()`** turns calls and clusters into dPFs.

Each stage carries the config it was run with, and a later stage refuses results that were made with different configs. To change a setting, start again from `prepare()`.

## Workers

The discordance fit is the slow part, and the only one that runs in several processes. `n_jobs` in the config sets how many:

- `-1`, the default, uses half of the processors the process is allowed to use, and never more than 8.
- A positive number asks for that many workers. `1` fits in the calling process.

Each worker computes on one thread. Proteins are fitted in groups of the same shape: the same number of rows and, under `wls`, the same answer to whether any weight differs from 1. A worker takes one group at a time, so a table whose proteins all fall into one group is fitted without workers. The p-values do not depend on the number of workers.

If the pool of workers cannot be started, or breaks during the fit, the fit runs in the calling process and says so with a `ProteoForgeParallelFallbackWarning`. The results are the same.

## Warnings and errors in Python

What the command prints as `proteoforge: warning:` lines are ordinary Python warnings here, of three classes:

- `ProteoForgeScopeWarning`: samples, proteins, or columns were left out ([Input table](Input-Table#what-is-left-out-with-a-warning)).
- `ProteoForgeInputWarning`: the intensities look like another scale than `input_is_log2` says ([Input table](Input-Table#raw-or-log2)).
- `ProteoForgeParallelFallbackWarning`: the fit ran without workers.

A pipeline that should stop when a sample or protein is dropped can turn the first into an error. Save this as `strict.py`:

<!-- file: strict.py -->
```python
import warnings

from proteoforge import Config, ProteoForgeScopeWarning, discover

warnings.simplefilter("error", ProteoForgeScopeWarning)
try:
    discover("peptides.csv", Config.from_yaml_path("config.yaml"))
except ProteoForgeScopeWarning as warning:
    print("stopped:", str(warning).split(";")[0])
```

```console
$ python strict.py
stopped: Dropped 1 protein(s) with fewer than 4 peptides
```

Every error ProteoForge raises on its own account is a `ProteoForgeError`, so one `except` catches them all:

- **`ProteoForgeValidationError`**: the table or the config breaks a rule.
- **`ProteoForgeIOError`**: a file or folder cannot be read or written.
- **`ProteoForgeMissingExtraError`**: a [figure](Figures) is asked for and matplotlib is absent.

## Where next

- [Results](Results): what is in the folder a run writes.
- [Configuration](Configuration): every setting the config file can hold.
- [API reference](API-Reference): the signature of every public function.
