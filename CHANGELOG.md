<!-- markdownlint-disable MD024 -->

# Changelog

All notable changes to ProteoForge are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows [Semantic Versioning](https://semver.org/). Until 1.0, any version may change the API, the command line, and the result files.

## [Unreleased]

## [0.1.0] - 2026-11-19

The first release on PyPI. `discover()` runs the four stages in one call, `proteoforge.plot` draws two figures of one protein, and a user guide covers the input table, the method, the results folder, and the limits. The results folder gains a table of peptide profiles and can be read back, and more input mistakes stop a run with a message that names them.

### Added

- **One call** (`discover()`): `discover(peptides, config)` runs the four stages and returns a `DiscoveryResult`. `peptides` is a Polars frame, a lazy frame, or the path of a Parquet, CSV, or TSV file.
  - `result.dataset`, `result.discordance`, `result.clusters`, and `result.mapping` are what the four stage calls return.
  - `result.peptides` and `result.proteins` are the two tables of the results folder.
  - `result.save(out_dir)` writes the folder that `save_results()` writes.
  - `proteoforge run` calls `discover()`, so the command line and Python share one path.
- **User guide** ([wiki](https://github.com/eneskemalergin/ProteoForge/wiki)): pages on installing, the input table, imputation and weights, the way from a search engine's report to the input table, the method, running, the results folder, figures, configuration, limits, and the differences from the article, with a reference of every public name.
  - Its examples run on one table of 18 peptides that the Quick start builds, and each has been run against the package.
  - The pages are written in the `wiki/` folder and published from `main`.
- **Figures** (`proteoforge.plot`): two figures of one protein, drawn with matplotlib from the result of `discover()`. They need the new `plots` extra: `pip install "proteoforge[plots]"`, with matplotlib 3.8.4 or newer.
  - `plot.peptide_profiles(result, protein_id)`: one line per peptide through its median normalized intensity in each condition, colored by dPF. A filled marker is a discordant peptide.
  - `plot.peptide_clusters(result, protein_id)`: the distances between the peptide profiles as a square map, with the peptides ordered by cluster and a dPF marker beside each row.
  - Both return a matplotlib `Figure` that a notebook shows as the last value of a cell. They keep no pyplot state.
  - Without matplotlib they raise `ProteoForgeMissingExtraError`, an `ImportError` that names the extra. Importing `proteoforge` does not import matplotlib.
  - `plot` and `ProteoForgeMissingExtraError` join the public names.
- **Public names** (`proteoforge`): `read_peptides`, `read_provenance`, `ProteoForgeError`, and `ProteoForgeParallelFallbackWarning` can be imported from the top-level package.
  - `ProteoForgeError` is the base class of every error the package raises.
  - `__all__` is the list of public names. A name under a submodule is internal unless it is in that list.
- **Single-step correction** (`Config.correction_within`, `Config.correction_global`): `none` leaves one of the two correction steps out. The defaults stay Bonferroni within a protein and Benjamini-Hochberg across proteins.
  - `correction_within: none`: the raw p-values of all tested peptides are adjusted once, as one family, and `within_p_value` equals `raw_p_value`.
  - `correction_global: none`: the within-protein values are final, `adjusted_p_value` equals `within_p_value`, and `fdr` applies within each protein.
  - `none` for both is rejected.
- **Grand-mean centering** (`Config.centering`): `grand_mean` centers each peptide on the mean of its condition means, for a design without a control. The default stays `control`, the mean of the peptide's control samples.
  - With `grand_mean`, the calls, the clusters, and the dPFs are the same whichever condition `control_condition` names. With `control` they depend on it.
  - The two centerings are not two ways to write one model: on the same data they give different p-values and different calls.
  - A condition with more samples does not pull the center. In a balanced design the center is the mean over all samples.
  - The saved `config.yaml` holds `centering`, and `run.json` records it under `settings`.
- **Profile table** (`profiles.parquet`, `profiles.tsv`, `DiscoveryResult.profiles`): the results folder holds one row per tested peptide and condition, with the peptide's median log2 intensity and its median normalized intensity there.
  - Which way a discordant peptide moved, and by how much, can be read from the folder: the difference of two `median_log2` values is a log2 fold change.
  - `median_normalized` is the profile that the clustering compares and that the figures draw.
  - The folder holds eight files. The format version stays 1: a file was added, and nothing was removed or changed.
- **Results read back** (`read_results()`, `SavedResults`): `read_results(folder)` reads a results folder that `proteoforge run` or `save_results()` wrote: its three tables with their types, its config, and its `run.json`.
  - `plot.peptide_profiles()` and `plot.peptide_clusters()` take what it returns, so a saved run is drawn without being run again, with the numbers a run in memory draws.
  - A folder without a finished run, written in a later format version, lacking a file, or holding a table of another kind is refused with `ProteoForgeIOError`.
- **A warning on the intensity scale** (`ProteoForgeInputWarning`): `prepare()` warns when the intensities it uses contradict `input_is_log2`. Both mistakes run without an error and change every p-value.
  - Every value between 1 and 50 with `input_is_log2: false`: the values look like log2, and they are log-transformed a second time.
  - A value above 100 with `input_is_log2: true`: the values look raw, and they are used as they are.
  - Only the values that are used are looked at: those of the configured samples and of the proteins that are tested.
  - `ProteoForgeInputWarning` joins the public names. The command line prints it as one `proteoforge: warning:` line.

### Changed

- **Unknown config keys** (`Config.from_dict()`, `Config.from_yaml()`, `Config.from_yaml_path()`): a key that is not a `Config` field is rejected with `ProteoForgeValidationError`, and the message names it. A misspelled key such as `min_peptide` was ignored, and the default applied.
  - `profile_aggregation` is rejected like any other unknown key. It was accepted when its value was `median`.
- **Cut names** (`Config.cut`): `dynamic_tree` is now `elbow`, and `fixed_height` is now `fixed_count`. The old names are rejected. Only the names change: the rules, the default `hybrid_outlier`, and every result stay the same.
  - `elbow` cuts where the merge distance accelerates most. It is not the dynamicTreeCut algorithm.
  - `fixed_count` cuts the tree into `fixed_n_clusters` clusters. No height is involved.
  - The `cut_method` column of `ClusterResult.table` holds the new names.
- **Argument names of the stages** (`run_discordance()`, `run_cluster()`, `assign_proteoforms()`): the prepared dataset is `dataset` and the cluster result is `clusters` in every stage, as in `save_results()` and on `DiscoveryResult`. They were `prepared` in the three stage functions and `cluster` in `assign_proteoforms()`. A call that passes them by position is not affected.

### Fixed

- **Parallel fitting wherever the program starts** (`run_discordance()`): the fit uses the requested number of workers from a script without an `if __name__ == "__main__":` block, a notebook cell, `python -c`, and a program read from standard input. All four ran on one core with a `ProteoForgeParallelFallbackWarning`.
  - The worker processes start without the caller's main module. They ran it again, so a script without the block failed inside every worker with a traceback before the fit fell back.
  - A notebook cell, `python -c`, and standard input were refused before any worker started, because a main module without a file of its own was taken for one that workers cannot start from.
  - The fallback to one core remains for a worker pool that fails for another reason.
- **A biological weight of 1** (`Config.wls_biological_weight`): the WLS fit accepts 1, the top of the range the setting documents. The value passed the configuration check and then stopped the fit with a `ValueError`.
- **Where a warning points** (`ProteoForgeParallelFallbackWarning`): the warning names the line of your code that made the call, as a `ProteoForgeScopeWarning` does. It named a line inside the package.
- **A text table without rows** (`prepare()`, `prepare_from_parquet()`): a CSV or TSV file that holds a header and no rows is rejected as an empty peptide table, and so is an empty frame of text columns. The message said that `intensity` must be numeric.
- **Workers the system refuses** (`run_discordance()`): when the operating system refuses the worker pool or one of its processes, for example at a limit on the number of processes, the fit runs on one core with a `ProteoForgeParallelFallbackWarning`. It stopped with an `OSError`.
- **Config values of the wrong type** (`Config`): a setting whose value has the wrong type is rejected with `ProteoForgeValidationError`, and the message names the setting.
  - A list or a mapping for `model` or `cut` raised a `TypeError`, which the command line showed as a traceback.
  - A number with a fraction for an integer setting, such as `min_peptides: 2.5`, lost its fraction without a word. `true` and `false` were read as 1 and 0, for an integer and for a numeric setting.
  - A number written as text, such as `"5"`, and a whole number written with a fraction, such as `5.0`, are accepted as before.
- **Input mistakes named by their cause** (`prepare()`, `discover()`, `read_peptides()`): four mistakes get a message that says what is wrong.
  - A file in which no row belongs to a configured sample is rejected for the samples that are missing, as a frame is. It was rejected as an empty peptide table.
  - A peptide table or a provenance table that is not a Polars frame, such as a file path or a pandas frame, is rejected with `ProteoForgeValidationError`. It raised an `AttributeError`.
  - A provenance table with a column that the peptide table already has is rejected. The peptide table's values were used and the given ones dropped without a word.
  - A provenance frame without a key column is rejected with the message a provenance file gets. It raised an error of Polars.
- **Provenance values are checked** (`prepare()`, `discover()`, `read_provenance()`): a value of `is_real`, `is_complete_missing`, or `weight` that cannot be what the column holds is rejected with `ProteoForgeValidationError`, and the message names the column.
  - A mask is read from Boolean values, from the numbers 0 and 1, and from the text `true` and `false` in any letter case. Any other value is rejected. Text masks in a provenance frame were all read as true, a number other than 0 counted as true, and text masks in the peptide table raised an error of Polars.
  - Under `model: wls`, a mask without a value is rejected, and so is a weight that is missing, not finite, or negative. One such weight left every peptide of its protein without a p-value, and a missing mask was read as false.
  - A `weight` column that is not numeric is rejected by name. It raised an error of Polars.
  - A provenance table has to be a `DataFrame`. A `LazyFrame` is rejected with that advice.
- **Settings in the run record** (`run.json`): `settings` repeats every setting of the analysis. It held eight of them and left out `input_is_log2`, `wls_biological_weight`, and the five clustering settings beside `cut` and `linkage`.
  - The design, the names of the input columns, and `n_jobs` stay in `config.yaml` only.
  - The format version stays 1: keys were added, and none was removed or changed.
- **Names in a config file read as written** (`Config.from_yaml()`, `Config.from_yaml_path()`): condition names, sample IDs, and the names in `column_map` are taken as the file writes them. YAML read `NO` as false, `01` as 1, and `1.50` as 1.5, so a sample written that way was missing from the table or matched another one.
  - A key written twice in one mapping is rejected, with the line where it repeats. YAML kept the second value, so a condition listed twice lost its first samples without a word.
  - `Config.from_dict()` rejects two condition names that are the same text, such as `1` and `"1"`, and a condition name or sample ID that is true, false, a list, or a mapping. It kept one of the two conditions, and turned the others into text.
- **Protein groups with an empty member** (`prepare()`, `read_peptides()`): spaces around an accession are ignored and an empty one is skipped, so `;P1` becomes `P1`. It became the empty ID, and every protein written that way was tested as one.
  - A group of separators alone, and an ID that is empty or only spaces, is rejected as a missing ID.
- **A `column_map` entry for a column the file lacks** (`read_peptides()`, `prepare_from_parquet()`, `discover()`): it is rejected, and the message names it. The entry was ignored, and a column with ProteoForge's name, when the file had one, was read in its place.
- **IDs in a provenance file read as text** (`read_provenance()`): the key columns of a CSV or TSV file are read as text, as in the peptide table, so `007` keeps its zeros. They were read as numbers, and their keys then matched no peptide.
  - A provenance file that cannot be read raises `ProteoForgeIOError`. It raised an error of Polars.
- **Messages that named the wrong cause**:
  - A provenance table with two rows for one peptide and sample is rejected as such. The message reported duplicate keys in the peptide table.
  - A sample listed twice in one condition is named with its condition. The message said that it was in more than one condition.
  - A provenance table without a key column is told that `column_map` does not apply to it.
  - `Config.from_dict()` given something other than a mapping says so. The message reported unknown keys.
  - A results folder whose `run.json` holds no format version is refused as not a results folder. The message reported format version `None`.
- **The worker count of a stage** (`run_discordance(n_jobs=...)`): 0 and numbers below -1 are rejected, as in `Config.n_jobs`. The fit ran on one core and recorded the number as given.

### Removed

- **Deprecated input helpers** (`proteoforge.io`):
  - `read_design()`: put the design in `Config.conditions`.
  - `peptides_from_frame()`: pass the frame to `prepare()`, which applies `Config.column_map`.
- **FASTA readers** (`proteoforge.intel.parser.fasta`, `proteoforge.io.read_fasta()`): the engine reads no sequences, and nothing replaces them.
- **Correction shim** (`proteoforge._correction`): import `p_adjust`, `p_adjust_by_group`, and `VALID_METHODS` from `proteoforge` or `proteoforge.correction`.
- **eBayes model name** (`model="ebayes"`): it is rejected like any unknown model. No version implemented it.
- **Profile builder protocol** (`proteoforge.clustering.ProfileBuilder`): it had no implementation and no caller.

## [0.0.5] - 2026-11-07

A whole run from one command. `proteoforge run` takes a peptide table and a config file, runs the four stages, and writes a results folder. `save_results()` writes the same folder from Python, `prepare()` applies the documented input rules, and clustering covers every protein in scope.

### Added

- **Command line** (`proteoforge run <peptides> --config <config.yaml> --out <dir>`): runs the four stages and writes the results folder.
  - `--overwrite` replaces an earlier results folder. The folder is checked before the run starts.
  - A rejected input, config, or folder ends with one `proteoforge: error:` line on stderr and exit code 1.
  - Each ProteoForge warning is one `proteoforge: warning:` line.
- **Results folder** (`save_results(out_dir, dataset, discordance, clusters, mapping)`): the tables, the settings, and the record of one run.
  - `peptides.parquet` and `peptides.tsv`: one row per tested peptide, with `raw_p_value`, `within_p_value`, `adjusted_p_value`, `is_discordant`, `fit_status`, `cluster_id`, `dpf_id`, and the carried per-peptide columns.
  - `proteins.parquet` and `proteins.tsv`: one row per tested protein, with `n_peptides`, `n_discordant`, `n_clusters`, `n_dpf`, `n_singletons`, `is_differential`, and the carried per-protein columns.
  - `config.yaml`: reads back to the `Config` of the run.
  - `run.json`: the format version, the package versions, the input file's name and sha256, the settings, the samples used and left out, the dropped proteins, the carried and left-out columns, and the result counts.
  - The tables and `config.yaml` are byte-identical for identical input.
  - A folder or file that cannot be written raises `ProteoForgeIOError`, and a folder with a `run.json` always holds one finished run.
- **Carried columns** (`prepare()`): extra input columns stay with the run and reach the result tables.
  - One value per protein: kept in `PreparedDataset.carried_protein_columns`.
  - One value per peptide: kept in `PreparedDataset.carried_peptide_columns`.
  - Varying within a peptide, or of a nested or binary type: left out, named in a warning, and recorded in `metadata["extra_columns_left_out"]`.
  - Named like a result column, such as `dpf_id`: the table is rejected.
  - `read_peptides()` returns every column of the file.
- **Scope warnings** (`ProteoForgeScopeWarning`): the category of every warning about samples, proteins, or input columns that are left out of a run.
- **Input record** (`prepare_from_parquet()`): the input file's name and sha256, in `PreparedDataset.metadata` as `input_file` and `input_sha256`.
- **FASTA parser** (`proteoforge.intel.parser.fasta`): UniProt FASTA to a Polars table, with header parsing, sequence validation, molecular weight, and skip accounting in `FastaParseResult`.
- **Repository**:
  - `CITATION.cff` and a README citation for the article in the *Journal of Proteome Research* (2026, doi:10.1021/acs.jproteome.5c01235).
  - A rewritten README: the four method stages from the article, what "imputation-aware" means for RLM and WLS, install and quick start steps, and links to the analysis repository and its Zenodo snapshot.
  - CI on `main` and `dev`: Python 3.12 on Linux (x64, arm64) and macOS (arm64), Python 3.13 and 3.14 on Linux x64, with coverage, dependency-floor, packaging, and runtime-audit jobs.

### Changed

- **Small proteins** (`prepare()`): proteins with fewer than `min_peptides` peptides are dropped and reported. The whole table was rejected when one protein was too small.
  - They are listed in `PreparedDataset.dropped_proteins` with their peptide counts.
  - They are removed before normalization and are in no result table and no correction family.
  - A table in which no protein has `min_peptides` peptides is still rejected. The default `min_peptides = 4` is unchanged.
- **Missing values** (`prepare()`): a table with a missing value raises `ProteoForgeValidationError`.
  - A null intensity: `prepare()` warned, and `run_discordance()` then failed.
  - A peptide without a row for one of the configured samples: it was fitted on the rows it had, without a warning.
- **Clustering** (`run_cluster()`): every protein in scope is clustered, not only those with discordant peptides.
  - `ClusterResult.table` and `ProteoformMappingResult.table` have `cluster_id` on every peptide. Canonical proteins still receive `dpf_id = 0`.
  - `ClusterResult.metadata` gains `n_proteins`, and `n_discordant_proteins` counts discordant proteins only.
  - Proteins are clustered in-process. A process pool was slower than serial clustering on every tested dataset.
- **RLM speed** (`run_discordance()`): the default RLM model is 33% to 54% faster.
  - The Huber scale update runs in a numba kernel, and the weighted least-squares step makes one pass fewer over the design.
  - Discordance calls are unchanged. P-values match the previous implementation to within the IRLS convergence tolerance.
- **Worker count** (`n_jobs=-1`): counts only the CPUs the process may use (for example under `taskset` or a SLURM allocation) before taking half, capped at 8.
- **Dependencies**: the minimum numba is 0.61.2, because 0.61.0 does not support NumPy 2.2. All runtime floors are tested in CI.
- **Repository**:
  - The README describes full-scope clustering.
  - The q-value test compares against a SciPy smoothing-spline oracle instead of skipping.

### Fixed

- **Error types**: a rejected config or table raises `ProteoForgeValidationError`, and an unreadable file raises `ProteoForgeIOError`. These cases raised errors of PyYAML, the operating system, or Polars, or a plain `ValueError` or `TypeError`.
  - `Config.from_yaml()`: text that is not valid YAML.
  - `Config.from_dict()` and the YAML loaders: a value of the wrong type, such as text for `fdr` or an unknown `column_map` key. The message names the key.
  - `prepare()`: a missing required column, a non-numeric intensity column, or a `column_map` entry that would rename a column to the name of another one. The message names a missing column.
  - `Config.from_yaml_path()`, the peptide file readers, and `prepare()`: a file or table that cannot be read.
- **Config booleans** (`input_is_log2`): the value must be `true` or `false`. Quoted text such as `"false"` counted as true.
- **Identifiers** (`prepare()`): protein, peptide, and sample IDs of any type are accepted and cast to strings.
  - An in-memory table with integer or categorical IDs failed with a Polars error, in `prepare()` or in a later stage, and so did a lazy table or a CSV file with numeric sample IDs.
  - A row without a protein, peptide, or sample ID is rejected. Such a row was dropped as an unlisted sample or counted as a peptide or protein of its own.
- **CSV and TSV input**: each column's type comes from all of its rows, and the ID columns are read as text. A value such as `NA` far down the intensity column stopped the read with a Polars error, and an ID such as `007` lost its zeros.
- **Family size** (`p_adjust()`): `n_tests` follows `n` of R `p.adjust`.
  - A positive `n_tests` below the number of p-values is rejected. It returned values that were not adjusted p-values, negative ones for `hochberg`.
  - `fdr_bh` and `BY` with `n_tests` above the number of p-values match `p.adjust(p, method, n = n_tests)`. They ranked the given p-values as the largest of the family, which gave adjusted values that were too small.
  - Results with the default `n_tests` are unchanged, and so are discordance calls.
- **RLM zero scale** (`run_discordance()`): the RLM model keeps fitting when the Huber scale of one peptide's model reaches zero during iteration. It raised `ValueError` when other models in the same batch were still iterating.
  - That peptide gets `fit_status` `zero_robust_scale`, as it does when the scale is zero at the start.
  - No dataset is known to reach this state.
- **Reproducibility** (`prepare()`): identical input gives bit-identical results. The per-peptide control mean used a parallel group-by whose summation order changed between runs, which moved normalized intensities and p-values in the last bits (up to about 1e-9 relative on the test datasets).
- **Worker threads** (`run_discordance()`): each worker process starts with one BLAS, OpenMP, numba, and Polars thread. The limit was set inside the workers after NumPy had loaded, so a worker could start one BLAS thread per CPU.

### Removed

- **Clustering workers**: the `n_jobs` argument of `run_cluster()` and the clustering `n_jobs_*` and `parallel_fallback*` metadata fields.
- **Documentation site**: the MkDocs site, the `docs/` pages, and the `docs` extra. The user guide is being rewritten.
- **Placeholder extras**: `intel`, `plots`, `interactive`, `cli`, and `ref`, which installed packages that ProteoForge does not import yet.
- **Repository**: the Python 3.15 classifier, the issue and pull request templates, and the deferred CodSpeed workflow.

## [0.0.4] - 2026-06-10

Two more correction methods, Storey q-values and Hommel, in a `proteoforge.correction` subpackage.

### Added

- **Correction methods** (`p_adjust()`): `qvalue` and `hommel`, both valid for `correction_within` and `correction_global`.
  - `qvalue`: Storey q-values with GCV pi0 on the shipped lambda grid (`proteoforge.correction.qvalue`).
  - `hommel`: R `p.adjust` parity, including `n_tests` padding.
- **Correction subpackage** (`proteoforge.correction`): `p_adjust`, `p_adjust_by_group`, and `VALID_METHODS`, also exported from `proteoforge`.
- **Documentation**: a multiple-testing correction page, with navigation entries for correction and clustering.

### Changed

- **Hommel**: an O(n) kernel in `correction._hommel`, with R `p.adjust` parity unchanged.
- **Correction code**: moved from `_correction.py` into `proteoforge.correction` (`_methods`, `qvalue/`). `_correction.py` remains as a backward-compatible re-export.
- **Documentation**:
  - User docs: discordance batching and `metadata`, WLS weight tiers, the correction fields of the config YAML, the shipped and planned list, and cross-links between guides.
  - README and docs index: the pipeline diagrams and the correction summary match the shipped pipeline.

### Removed

- **IHW**: the experimental `proteoforge.correction.ihw` subpackage, which no version shipped.

## [0.0.3] - 2026-06-08

Clustering and dPF assignment, the last two steps of the prepare -> discordance -> cluster -> dPF pipeline.

### Added

- **Clustering and dPF assignment** (`run_cluster()`, `assign_proteoforms()`): peptide clusters per protein and a dPF for each peptide, returned as `ClusterResult` and `ProteoformMappingResult`.
  - Numba clustering geometry under `proteoforge.clustering`: Euclidean pdist, Ward linkage, and the hybrid outlier cut.
  - A clustering page in the user docs.
- **Exceptions**: `ProteoForgeValidationError` and `ProteoForgeIOError` on the top-level `proteoforge` import.
- **Result contract** (`DiscordanceResult.table`): validated at construction.

### Changed

- **CI**: a single Ubuntu job on Python 3.12 until v0.1.0, with the full OS and version matrix deferred. Python 3.15 is excluded while still in beta.

### Fixed

- **Missing input** (`prepare_from_parquet()`): a missing path raises `ProteoForgeIOError`.

## [0.0.2] - 2026-06-06

Discordance testing with WLS and RLM models.

### Added

- **Discordance** (`run_discordance()`): the peptide discordance test and its `DiscordanceResult`, exported from `proteoforge` and `proteoforge.discordance`.
  - Models: the `DiscordanceModel` protocol, batched WLS, and vectorized Huber RLM (IRLS).
  - Execution: shape-group batching, a spawn process pool, and `fit_status` with `skip_reason_counts`.
  - WLS weights: derived from the `is_real` and `is_complete_missing` masks and `wls_biological_weight`.
- **Multiple testing** (`p_adjust`): NumPy-only BH, Bonferroni, Holm, Hochberg, and BY.
- **Progress bars**: `WeightedProgress` and `progress_enabled()` for tqdm-backed bars in a terminal, a notebook, or piped output.
- **Tests**: `Config.from_dict` validation, prepare and provenance failure paths, the correction methods, WLS and RLM discordance, fit-status metadata, `load_fixture_bundle`, and `_resolve_n_jobs(-1)`.
- **Documentation**: a discordance page.

### Changed

- **Config**: discordance reads `fdr`, `n_jobs`, and the correction fields, and `wls_biological_weight` drives the mask-derived WLS weights.
- **Progress** (`run_discordance(show_progress=True)`): a peptide-weighted bar that updates as parallel batches complete, with sub-second elapsed times. It is off when output is not interactive or `TQDM_DISABLE` is set.
- **Worker pool**: shut down with `shutdown(cancel_futures=True)` on an error or interrupt, so no worker process is left behind.
- **Tests**: `testpaths = ["tests"]` in `pyproject.toml`, duplicate and self-referential tests removed, and stronger prepare and discordance integration assertions.

### Fixed

- **Default correction**: Bonferroni within a protein and BH globally (`bonferroni` + `fdr_bh`).
- **WLS input** (`prepare()`): the WLS model requires both mask columns or `weight`, with no silent unit weights.
- **Config**:
  - `model='ebayes'` is rejected at `Config` construction.
  - A missing `control_condition` in `Config.from_dict` raises `ProteoForgeValidationError` instead of `KeyError`.
- **Documentation**: the `is_discordant` column name, join-on-keys guidance, runtime dependencies, and provenance wording.

## [0.0.1] - 2026-06-03

The first version: peptide I/O, validation, and control-relative normalization.

### Added

- **Config** (`Config`): YAML loading, with the experimental design and sample scope taken from `conditions`.
- **Peptide I/O**: long-format Parquet, CSV, and TSV input with column harmonization and lazy Parquet scans.
- **Preparation** (`prepare()`, `prepare_from_parquet()`): the `PreparedDataset` long-format handoff, with a documentation page.
  - Control-relative normalization (`intensity_normalized`) with Polars window expressions.
  - Provenance columns (`is_real`, `is_complete_missing`, `weight`) for imputation-aware models.
  - Validation: duplicate keys rejected, a minimum number of peptides per protein, and scope and design checks.
- **Command line**: the `proteoforge --version` entry point.
- **Tests**: unit and regression tests for normalization.

### Changed

- **Python**: minimum 3.12, test target 3.12 to 3.15.
- **Dependencies**: NumPy 2.2+, Polars 1.26+, and PyYAML.

[Unreleased]: https://github.com/eneskemalergin/ProteoForge/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/eneskemalergin/ProteoForge/releases/tag/v0.1.0
