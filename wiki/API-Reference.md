# API reference

Every public name of ProteoForge, with its signature and one line on what it is. The public names are the ones `import proteoforge` offers directly, 31 in all; anything reached only through a submodule is internal. Each entry links to the page that explains it, and `help(proteoforge.discover)` prints the full documentation of any of them. The command line has one command, `proteoforge run`, which is on [Running](Running#the-command).

```python
import proteoforge as pf
```

## One call

- **`discover(peptides, config, *, provenance=None, show_progress=False)`** returns a `DiscoveryResult`. Runs the four stages on a file path, a Polars `DataFrame`, or a `LazyFrame`. [Running](Running#in-python)
- **`DiscoveryResult`** holds the result of one run. Attributes `dataset`, `discordance`, `clusters`, and `mapping` are the four stage results; `peptides`, `proteins`, and `profiles` are the three result tables; `save(out_dir, *, overwrite=False)` writes the results folder. [Running](Running#in-python)

## The four stages

- **`prepare(peptides, config, *, provenance=None)`** returns a `PreparedDataset`. Checks a frame against the input rules, drops what is out of scope, and normalizes. [Input table](Input-Table)
- **`validate_and_prepare(peptides, config, *, provenance=None)`** does what `prepare()` does; `prepare()` calls it.
- **`prepare_from_parquet(path, config, *, provenance=None)`** returns a `PreparedDataset`. The same for a Parquet, CSV, or TSV file, read lazily. [Running](Running#the-four-stages)
- **`run_discordance(dataset, *, batching="shape", show_progress=False, n_jobs=None)`** returns a `DiscordanceResult`. Tests every peptide and corrects the p-values; `n_jobs` overrides the config. [Discordance](Discordance)
- **`run_cluster(dataset, discordance, *, show_progress=False)`** returns a `ClusterResult`. Clusters the peptides of each protein. [Clusters and dPFs](Clusters-and-dPFs)
- **`assign_proteoforms(dataset, discordance, clusters)`** returns a `ProteoformMappingResult`. Turns calls and clusters into dPFs. [Clusters and dPFs](Clusters-and-dPFs#from-clusters-to-dpfs)
- **`save_results(out_dir, dataset, discordance, clusters, mapping, *, overwrite=False)`** returns the folder as a `Path`. Writes the results folder from the four stage results. [Results](Results)

## What the stages return

Each is a frozen dataclass with the `config` of the run, a Polars table, and a `metadata` dictionary of counts and settings.

- **`PreparedDataset`**: `peptides` is the long table with `intensity_normalized`. Also `sample_ids`, `condition_levels`, `dropped_proteins`, `carried_peptide_columns`, `carried_protein_columns`, and the counts `n_proteins` and `n_peptides`. [Discordance](Discordance#what-the-test-sees)
- **`DiscordanceResult`**: `table` has one row per tested peptide with the three p-values, `is_discordant`, and `fit_status`. Also `n_discordant` and `discordant`, the rows that are. [Discordance](Discordance#from-p-value-to-call)
- **`ClusterResult`**: `table` has the `cluster_id` of every peptide. Also `n_clusters`. [Clusters and dPFs](Clusters-and-dPFs#where-the-tree-is-cut)
- **`ProteoformMappingResult`**: `table` has the `dpf_id` of every peptide. Also `n_differential_peptides` and `n_singletons`. [Clusters and dPFs](Clusters-and-dPFs#from-clusters-to-dpfs)

## Configuration

- **`Config(control_condition, conditions, ...)`** is the frozen configuration; every other setting has a default. Made from a file with `Config.from_yaml_path(path)`, from text with `Config.from_yaml(text)`, or from a dictionary with `Config.from_dict(data)`; `replace(**changes)` gives a changed copy, `to_yaml()` and `to_dict()` return it as YAML text and as a dictionary, and `to_json_schema()` describes the file. [Configuration](Configuration)
- **`ColumnMap(protein_id="protein_id", ...)`** holds the names of ProteoForge's columns in your table. It is the type of `Config.column_map`. [Input table](Input-Table#other-column-names)
- **`DesignTable`** is the design in table form: `sample_ids`, `sample_to_condition`, and `condition_to_samples`. `Config.to_design_table()` returns one.

## Reading files

- **`read_peptides(path, config)`** returns a Polars `DataFrame`. Reads a peptide file the way a run does, with the column names mapped and the samples restricted to the config, and without normalizing. [Input table](Input-Table#files-and-frames)
- **`read_provenance(path, *, fmt="auto")`** returns a Polars `DataFrame`. Reads a provenance table for the `provenance` argument. [Imputation and weights](Imputation-and-Weights#in-python)
- **`read_results(folder)`** returns a `SavedResults`. Reads a results folder back, with its tables in their types. [Results](Results#reading-the-tables-from-code)
- **`SavedResults`** holds a results folder read back: `folder`, `config`, the `peptides`, `proteins`, and `profiles` tables, and `record`, the content of `run.json`. The figure functions take it. [Figures](Figures#from-a-results-folder)

## Multiple testing

These are the correction functions the discordance stage uses, for use on p-values of your own.

- **`p_adjust(pvalues, method, n_tests=None)`** returns the adjusted p-values as a NumPy array. `n_tests` sets the size of the family when it is larger than the array. [Configuration](Configuration#correction)
- **`p_adjust_by_group(pvalues, group_codes, method)`** returns the adjusted p-values, adjusted separately within each group.
- **`VALID_METHODS`** is the set of method names the two functions accept.

## Figures

- **`plot`** is the module that holds the two functions below: `from proteoforge import plot`.
- **`plot.peptide_profiles(result, protein_id)`** returns a matplotlib `Figure` of one protein's peptide profiles. [Figures](Figures#profiles)
- **`plot.peptide_clusters(result, protein_id)`** returns a matplotlib `Figure` of the distances between them, by cluster. [Figures](Figures#clusters)

Both need the `plots` extra ([Installation](Installation#figures)).

## Errors and warnings

- **`ProteoForgeError`** is the base class of the three errors below. The three warnings are subclasses of `UserWarning`.
- **`ProteoForgeValidationError`**: the table or the config breaks a rule. [Input table](Input-Table#what-is-rejected)
- **`ProteoForgeIOError`**: a file or folder cannot be read or written.
- **`ProteoForgeMissingExtraError`**: a figure was asked for and matplotlib is not installed. It is also an `ImportError`.
- **`ProteoForgeScopeWarning`**: samples, proteins, or columns were left out. [Input table](Input-Table#what-is-left-out-with-a-warning)
- **`ProteoForgeInputWarning`**: the intensities look like another scale than `input_is_log2` says. [Input table](Input-Table#raw-or-log2)
- **`ProteoForgeParallelFallbackWarning`**: the fit ran without worker processes. [Running](Running#workers)

## Bundles and the version

- **`load_fixture_bundle(manifest_path)`** returns a `FixtureBundle`. Loads a dataset that is described by a `manifest.yaml`: a peptide file with its config.
- **`FixtureBundle`** is such a dataset: `load_config()`, `load_peptides()`, and `prepare()` give its config, its table, and its prepared dataset.
- **`__version__`** is the installed version as text.
