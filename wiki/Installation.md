# Installation

ProteoForge is a Python package with a command, `proteoforge`, that comes with it. It needs Python 3.12 or newer.

```bash
pip install proteoforge
```

With [uv](https://docs.astral.sh/uv/), `uv add proteoforge` adds it to a project and `uv pip install proteoforge` installs it into the active environment.

Check that both halves arrived, the command and the package:

```console
$ proteoforge --version
proteoforge [..]
$ python -c "import proteoforge; print(proteoforge.__version__)"
[..]
```

Each prints the installed version, shown here as `[..]`.

## What comes with it

| Package | Version      | Used for                       |
| ------- | ------------ | ------------------------------ |
| NumPy   | 2.2 or newer | the numerics                   |
| Polars  | 1.26 or newer | tables and files              |
| Numba   | 0.61.2 or newer | compiled kernels            |
| PyYAML  | 6.0.2 or newer | the config file              |
| tqdm    | 4.67 or newer | progress bars                 |

pandas, SciPy, and statsmodels are not needed. Parts of the clustering, of the robust fit, and of two correction methods are compiled by Numba the first time they run, which makes the first run on a machine slower than the ones after it; the compiled code is kept for later runs.

## Figures

The two [figures](Figures) are drawn with matplotlib, 3.8.4 or newer, which is not installed by default. The `plots` extra adds it:

```bash
pip install "proteoforge[plots]"
```

Without it everything else works, and a figure call stops with an error that names this command.

## Where it is tested

Every push and pull request to the `main` and `dev` branches is tested on Linux (x86-64 and arm64) and macOS (arm64) with Python 3.12, and on Linux x86-64 with Python 3.13 and 3.14. Windows is not tested ([Limits](Limits#the-software)).

## From source

To work on ProteoForge itself, clone the repository and let uv build the environment from the lock file:

```bash
git clone https://github.com/eneskemalergin/ProteoForge.git
cd ProteoForge
uv sync
```

`uv run pytest` then runs the tests, and `uv run proteoforge --version` the command.

## Where next

- [Quick start](Quick-Start): a first run on a table of 18 peptides.
