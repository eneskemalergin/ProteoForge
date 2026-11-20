<!-- markdownlint-disable MD033 MD041 -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/eneskemalergin/ProteoForge/main/assets/proteoforge-readme-header-dark.svg">
    <img src="https://raw.githubusercontent.com/eneskemalergin/ProteoForge/main/assets/proteoforge-readme-header-light.svg" alt="ProteoForge" width="420">
  </picture>
</p>

<p align="center">
  Imputation-aware differential proteoform discovery: find the peptides that break rank with their protein and group them into proteoforms.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12%2B-2D7D46?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/version-0.1.0-8B5CF6?style=flat-square" alt="v0.1.0">
  <a href="https://github.com/eneskemalergin/ProteoForge/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/eneskemalergin/ProteoForge/ci.yml?branch=main&style=flat-square&logo=github&label=CI" alt="CI"></a>
  <!-- <a href="https://codecov.io/gh/eneskemalergin/ProteoForge"><img src="https://img.shields.io/codecov/c/github/eneskemalergin/ProteoForge?branch=main&style=flat-square&logo=codecov&logoColor=white" alt="Coverage"></a> -->
  <img src="https://img.shields.io/badge/license-MIT-4B9D6E?style=flat-square" alt="MIT">
</p>

<p align="center">
  <a href="https://doi.org/10.1021/acs.jproteome.5c01235"><img src="https://img.shields.io/badge/paper-J.%20Proteome%20Res.%202026-0066CC?style=flat-square" alt="Paper: J. Proteome Res. 2026"></a>
  <a href="https://github.com/LangeLab/ProteoForge_Analysis"><img src="https://img.shields.io/badge/analysis-ProteoForge__Analysis-0F766E?style=flat-square&logo=github" alt="Analysis repository"></a>
  <a href="https://github.com/eneskemalergin/ProteoForge/blob/main/CITATION.cff"><img src="https://img.shields.io/badge/cite-CITATION.cff-0066CC?style=flat-square" alt="Citation"></a>
  <a href="https://github.com/eneskemalergin/ProteoForge/blob/main/CHANGELOG.md"><img src="https://img.shields.io/badge/changelog-CHANGELOG-E05D44?style=flat-square" alt="Changelog"></a>
  <a href="https://github.com/eneskemalergin/ProteoForge/issues"><img src="https://img.shields.io/badge/issues-GitHub-8B5CF6?style=flat-square" alt="Issues"></a>
</p>

> [!NOTE]
> All four stages of the published method ship today. `discover()` runs them in one call, `proteoforge run` does the same from the command line, and each stage is also a call of its own: `prepare()`, `run_discordance()`, `run_cluster()`, and `assign_proteoforms()`. The package is pre-1.0, and the API can still change.

ProteoForge finds differential proteoforms in bottom-up proteomics data. Protein by protein, it tests which peptides change across conditions differently from their sibling peptides, clusters peptides with similar condition profiles, and assigns each peptide to a differential proteoform (dPF):

- `dPF_0`: the canonical proteoform, peptides that move with the protein.
- `dPF_1`, `dPF_2`, ...: a multi-peptide cluster that contains at least one discordant peptide.
- `dPF_-1`: a single discordant peptide in a cluster of its own, often a PTM or a variant.

**Imputation-aware.** ProteoForge does not impute. It takes an already-imputed peptide matrix and offers two ways to keep imputed values from steering the test. The default robust linear model (RLM, Huber) is not told which values were imputed: it gives less weight to any value far from the fit, imputed or measured. The weighted model (WLS) uses imputation provenance for each value: measured values get weight 1, values imputed for a whole condition get a configurable weight (default 0.5), and sparsely imputed values get a weight near zero. A `weight` column of your own can take the place of the provenance, and WLS refuses to run with neither.

ProteoForge does not search, identify, or quantify peptides; it starts from a peptide-level quantitative table.

## Method

The four stages of the method, as described in the article, and the function that runs each one:

```mermaid
flowchart LR
  IN["Imputed peptide table<br/>+ Config"] --> N["1. Data processing<br/>prepare()"]
  N --> D["2. Discordant peptides<br/>run_discordance()"]
  D --> C["3. Peptide clustering<br/>run_cluster()"]
  C --> P["4. Proteoform building<br/>assign_proteoforms()"]
  P --> R["ProteoformMappingResult<br/>dPF_0, dPF_1+, dPF_-1"]

  style N fill:#0D9488,color:#fff
  style D fill:#0D9488,color:#fff
  style C fill:#0D9488,color:#fff
  style P fill:#0D9488,color:#fff
```

1. **Data processing** (`prepare()`): reads the long peptide table, validates it against the design in `Config`, and applies control-relative normalization: $\log_2$ when needed, per-sample z-scoring, then subtraction of each peptide's mean in the control condition. For a design without a control, `centering: grand_mean` subtracts the mean of the peptide's condition means instead, and the results no longer depend on which condition is named as control.
2. **Discordant peptides** (`run_discordance()`): for every peptide, fits a one-vs-rest interaction model, $\text{Intensity} \sim \text{Condition} \times \text{Peptide}$, against the other peptides of its protein. The interaction p-values are corrected in two steps, within each protein and then across proteins. Defaults: RLM, Bonferroni within, Benjamini-Hochberg across, and a peptide is discordant at adjusted $p \le 0.001$. Setting `correction_within` or `correction_global` to `none` leaves that step out.
3. **Peptide clustering** (`run_cluster()`): clusters each protein's peptide condition profiles with Ward linkage and cuts the tree with the hybrid outlier strategy by default.
4. **Proteoform building** (`assign_proteoforms()`): turns the clusters and discordance calls into dPF IDs.

Each stage returns a typed result (`PreparedDataset`, `DiscordanceResult`, `ClusterResult`, `ProteoformMappingResult`) that the next stage takes as input.

Supporting functions:

- **Input**: `read_peptides()` reads Parquet, CSV, or TSV, and `read_provenance()` reads imputation provenance from a file. A semicolon-separated protein group is reduced to one representative, preferring a six-character UniProt accession.
- **Multiple-testing correction**: `p_adjust()` and `p_adjust_by_group()` with `bonferroni`, `holm`, `hochberg`, `hommel`, `fdr_bh`, `BY`, and `qvalue` (Storey).

## Installation

ProteoForge needs Python 3.12 or newer. Runtime dependencies: NumPy 2.2+, Polars 1.26+, Numba 0.61.2+, PyYAML, and tqdm. CI tests Python 3.12 on Linux (x64, arm64) and macOS (arm64), and Python 3.13 and 3.14 on Linux x64. Windows is not tested.

```bash
pip install proteoforge
```

The [figures](https://github.com/eneskemalergin/ProteoForge#figures) need matplotlib 3.8.4 or newer, which the `plots` extra installs:

```bash
pip install "proteoforge[plots]"
```

To work on the package itself, clone it and build the environment with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/eneskemalergin/ProteoForge.git
cd ProteoForge
uv sync
```

Clustering, the RLM scale estimate, and the Hommel and q-value corrections use Numba; the first call compiles the kernels and caches them for later runs.

## Quick start

Run the four stages on a long-format peptide table. The experimental design and sample scope live in the config file. To try it on a table with a known answer, the [Quick start](https://github.com/eneskemalergin/ProteoForge/wiki/Quick-Start) of the user guide builds one of 18 peptides, `peptides.csv`, in a few lines; the commands below are its commands.

From the command line:

```bash
proteoforge run peptides.csv --config config.yaml --out results/
```

The same run in Python:

```python
from proteoforge import Config, discover

config = Config.from_yaml_path("config.yaml")
result = discover("peptides.csv", config)

result.peptides  # one row per peptide: p-values, call, cluster, dPF ID
result.proteins  # one row per protein: counts and the differential flag
result.save("results/")
```

`discover()` calls the four stages in order. They can also be called one by one, to stop between two of them or to look at what one returns:

```python
from proteoforge import (
    assign_proteoforms,
    prepare_from_parquet,
    run_cluster,
    run_discordance,
    save_results,
)

dataset = prepare_from_parquet("peptides.csv", config)
discordance = run_discordance(dataset)
clusters = run_cluster(dataset, discordance)
mapping = assign_proteoforms(dataset, discordance, clusters)
save_results("results/", dataset, discordance, clusters, mapping)
```

The command and both ways in Python write the same results folder:

- `peptides.parquet` and `peptides.tsv`: one row per tested peptide, with its three p-values, `is_discordant`, `fit_status`, `cluster_id`, and `dpf_id`, then the carried per-peptide columns.
- `proteins.parquet` and `proteins.tsv`: one row per tested protein, with `n_peptides`, `n_discordant`, `n_clusters`, `n_dpf`, `n_singletons`, and `is_differential`, then the carried per-protein columns.
- `profiles.parquet` and `profiles.tsv`: one row per tested peptide and condition, with the peptide's median log2 intensity and median normalized intensity there: which way a peptide moved, and by how much.
- `config.yaml`: the configuration of the run.
- `run.json`: package versions, the input file's name and sha256, the settings, the samples used, the dropped proteins, the carried and left-out columns, and the result counts.

An earlier results folder is replaced only with `--overwrite`, or `overwrite=True` in Python.

Example `config.yaml`:

```yaml
control_condition: control
conditions:
  control: [ctrl_1, ctrl_2, ctrl_3]
  treated: [treat_1, treat_2, treat_3]
input_is_log2: true
min_peptides: 4
model: rlm
fdr: 0.001
correction_within: bonferroni
correction_global: fdr_bh
```

The lines from `min_peptides` on are the defaults, written out.

The peptide table is in long format, one row per peptide and sample, with columns for protein, peptide, sample, and intensity; `Config.column_map` maps your column names onto these. Intensities must be imputed: `prepare()` rejects a null, NaN, or infinite value, and a peptide that has no row for one of the configured samples. Each condition needs at least two samples.

`prepare()` leaves out, with a warning, the samples that are not in the config and the proteins with fewer than `min_peptides` peptides (default 4). `dataset.dropped_proteins` lists those proteins with their peptide counts. Every other column of the table is carried: a column with one value per protein goes to `dataset.carried_protein_columns`, and a column with one value per peptide, such as a sequence or a start position, goes to `dataset.carried_peptide_columns`. A column that varies between the samples of a peptide is left out and named in a warning. `help(proteoforge.prepare)` lists the rules for the table.

For a table already in memory, pass a Polars `DataFrame` or `LazyFrame` to `discover()` or `prepare()`. For a file, pass its path to `discover()` or `prepare_from_parquet()`: the file is scanned lazily, only the columns the engine reads are loaded for the configured samples, and the extra columns are reduced to one row per peptide while they are read. To inspect the harmonized input without normalizing it, use `read_peptides(path, config)`.

## Figures

`proteoforge.plot` draws two figures of one protein from the result of `discover()`. It needs the `plots` extra (see [Installation](https://github.com/eneskemalergin/ProteoForge#installation)).

```python
from proteoforge import plot

profiles = plot.peptide_profiles(result, "PROT_A")
profiles.savefig("PROT_A_profiles.png", dpi=200)

clusters = plot.peptide_clusters(result, "PROT_A")
clusters.savefig("PROT_A_clusters.pdf")
```

<p align="center">
  <img src="https://raw.githubusercontent.com/eneskemalergin/ProteoForge/main/wiki/assets/plot-profiles-prot-a.png" alt="Profiles of the six peptides of one protein: four gray lines stay near zero, two blue lines rise together and are labelled dPF_1" width="640">
</p>

- `peptide_profiles()`: one line per peptide through its median normalized intensity in each condition, the profile that was clustered. The canonical peptides are gray, the first seven dPFs of several peptides each have a color of their own, and a discordant peptide on its own is black. A filled marker is a discordant peptide; an open one is a peptide that joined a dPF without being discordant itself.
- `peptide_clusters()`: the Euclidean distances between those profiles as a square map, divided by the largest one. The peptides are ordered by cluster, a white gap separates two clusters, and the marker beside each row gives the peptide's dPF and call.

Both return a matplotlib `Figure`. A notebook shows it when it is the last value of a cell; in a script, save it with `savefig()`. Without matplotlib, the two functions raise `ProteoForgeMissingExtraError`, which names the extra. Importing `proteoforge` does not import matplotlib.

## Documentation

The user guide is the [wiki](https://github.com/eneskemalergin/ProteoForge/wiki) of this repository:

- [Quick start](https://github.com/eneskemalergin/ProteoForge/wiki/Quick-Start): one small table from start to finish.
- [Input table](https://github.com/eneskemalergin/ProteoForge/wiki/Input-Table) and [Imputation and weights](https://github.com/eneskemalergin/ProteoForge/wiki/Imputation-and-Weights): what ProteoForge reads, and what it rejects.
- [Discordance](https://github.com/eneskemalergin/ProteoForge/wiki/Discordance) and [Clusters and dPFs](https://github.com/eneskemalergin/ProteoForge/wiki/Clusters-and-dPFs): what the method computes.
- [Running](https://github.com/eneskemalergin/ProteoForge/wiki/Running), [Results](https://github.com/eneskemalergin/ProteoForge/wiki/Results), [Figures](https://github.com/eneskemalergin/ProteoForge/wiki/Figures), and [Configuration](https://github.com/eneskemalergin/ProteoForge/wiki/Configuration): using it.
- [Limits](https://github.com/eneskemalergin/ProteoForge/wiki/Limits) and [Differences from the article](https://github.com/eneskemalergin/ProteoForge/wiki/Differences-from-the-Article): what to know before relying on a result.
- [API reference](https://github.com/eneskemalergin/ProteoForge/wiki/API-Reference): every public name.

The pages are written in the `wiki/` folder of this repository. `help(proteoforge.discover)` prints the documentation of any public function, and the [changelog](https://github.com/eneskemalergin/ProteoForge/blob/main/CHANGELOG.md) lists what changed in each version.

## Development

```bash
uv sync
uv run pre-commit install
```

Run the same checks as CI before pushing:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov=proteoforge --cov-report=term-missing
```

Tests use small fixtures in `tests/fixtures/`. `load_fixture_bundle()` loads a dataset described by a `manifest.yaml` (a peptide file plus its config).

Releases start at v0.1.0: pushing a `vX.Y.Z` tag on `main` builds the package and publishes it to PyPI through trusted publishing, with the version taken from the tag. The upload waits for a changelog section for that version and for a passing CI run on the tagged commit, so `main` is pushed first and the tag after CI passes.

## Citation

If you use ProteoForge, please cite:

> Ergin, E. K.; Conrrero, A.; Ferguson, K. M.; Lange, P. F. ProteoForge: An Imputation-Aware Framework for Differential Proteoform Discovery in Bottom-Up Proteomics. *J. Proteome Res.* **2026**, *25* (7), 3384-3398. <https://doi.org/10.1021/acs.jproteome.5c01235>

```bibtex
@article{Ergin2026ProteoForge,
  author  = {Ergin, Enes K. and Conrrero, Agustina and Ferguson, Kirsty M. and Lange, Philipp F.},
  title   = {ProteoForge: An Imputation-Aware Framework for Differential Proteoform Discovery in Bottom-Up Proteomics},
  journal = {Journal of Proteome Research},
  year    = {2026},
  volume  = {25},
  number  = {7},
  pages   = {3384--3398},
  doi     = {10.1021/acs.jproteome.5c01235}
}
```

`CITATION.cff` carries the same reference for GitHub's "Cite this repository" button.

### Reproducing the article

The analyses in the article were produced with the code in [LangeLab/ProteoForge_Analysis](https://github.com/LangeLab/ProteoForge_Analysis): the benchmarks, the simulation studies, and the hypoxia (NSCLC) application, as notebooks and scripts with setup instructions for Python and R. A snapshot with the input data and rendered notebooks is archived on Zenodo ([10.5281/zenodo.17795845](https://doi.org/10.5281/zenodo.17795845)). That repository is the version used in the article; this package is its maintained reimplementation, so defaults and numbers can differ between the two.

## References

- PeCorA: Dermit, M., et al. Peptide Correlation Analysis (PeCorA) Reveals Differential Proteoform Regulation. *J. Proteome Res.* 2021, *20* (4), 1972-1980. <https://doi.org/10.1021/acs.jproteome.0c00602>
- COPF: Bludau, I., et al. Systematic detection of functional proteoform groups from bottom-up proteomic datasets. *Nat. Commun.* 2021, *12*, 3810. <https://doi.org/10.1038/s41467-021-24030-x>

## License

MIT License. See [LICENSE](https://github.com/eneskemalergin/ProteoForge/blob/main/LICENSE) for details.

<p align="center">
    <em>Frost thins the thick stem,</em><br />
    <em>Peptides break their silent bond,</em><br />
    <em>New forms now emerge.</em>
</p>
