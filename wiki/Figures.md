# Figures

A row of the result table says that `A2` is discordant and in `dPF_1`. A figure shows what that looked like: which way the peptide went, how far from its siblings, and what moved with it. `proteoforge.plot` draws two figures, both of one protein of one result: a result in memory, or a results folder read back.

They are drawn with matplotlib, which ProteoForge does not install by default; it comes with the `plots` extra ([Installation](Installation#figures)).

The examples start in the folder that the [Quick start](Quick-Start) leaves. Save this as `figures.py`:

<!-- file: figures.py -->
```python
from proteoforge import Config, discover, plot

result = discover("peptides.csv", Config.from_yaml_path("config.yaml"))

plot.peptide_profiles(result, "PROT_A").savefig("PROT_A_profiles.png", dpi=144)
plot.peptide_clusters(result, "PROT_A").savefig("PROT_A_clusters.png", dpi=144)
plot.peptide_profiles(result, "PROT_B").savefig("PROT_B_profiles.png", dpi=144)
```

```console
$ python figures.py 2> /dev/null
$ ls *.png
PROT_A_clusters.png
PROT_A_profiles.png
PROT_B_profiles.png
```

## Profiles

`plot.peptide_profiles(result, protein_id)` draws one line per peptide through its profile: the median of its normalized intensity in each condition, the numbers that were clustered.

<p align="center">
  <img alt="Line plot of the six peptides of PROT_A across control and treated. Four gray lines stay near zero; two blue lines with filled markers rise to 0.63 and 0.70 and are labelled dPF_1." src="assets/plot-profiles-prot-a.png" width="760">
</p>
<p align="center"><sub><b>Figure 1.</b> <code>PROT_A</code>. The four canonical peptides stay near zero, the level of the control; <code>A2</code> and <code>A5</code> leave them together and form <code>dPF_1</code>.</sub></p>

- **Gray lines without markers** are the canonical peptides, `dPF_0`.
- **A colored line with round markers** is a peptide of a dPF. `dPF_1` to `dPF_7` each have a color of their own, the same in every figure; from `dPF_8` on they share one.
- **A black line with diamonds** is a discordant peptide on its own, `dPF_-1`.
- **A filled marker** means the peptide is discordant. **An open marker** is a peptide that joined a dPF through its cluster without being discordant itself.

The legend counts the peptides of each group. Up to four names are also written at the right edge: one for each dPF of several peptides, at the mean height of its line ends, and one for each peptide on its own, at the end of its line. With more than four, or when two names would touch, none is written.

<p align="center">
  <img alt="Line plot of the five peptides of PROT_B. Four gray lines stay near zero; one black line with diamond markers falls to about minus 1.3 and is labelled dPF_-1." src="assets/plot-profiles-prot-b.png" width="760">
</p>
<p align="center"><sub><b>Figure 2.</b> <code>PROT_B</code>. One peptide, <code>B3</code>, falls alone: discordant, in a cluster of its own, and so <code>dPF_-1</code>.</sub></p>

## Clusters

`plot.peptide_clusters(result, protein_id)` draws the distances between those profiles as a square map. The peptides are in the same order down the rows and along the columns, sorted by cluster.

<p align="center">
  <img alt="Square map of the distances between the six peptides of PROT_A. A2 and A5 form a light two-by-two block, the other four a light four-by-four block, and the two off-diagonal blocks are dark. A white gap separates the blocks." src="assets/plot-clusters-prot-a.png" width="700">
</p>
<p align="center"><sub><b>Figure 3.</b> <code>PROT_A</code>. A light cell is a pair of peptides with similar profiles. The two clusters are the two light blocks on the diagonal; the dark blocks beside them are the distance between the clusters.</sub></p>

- **The color** of a cell is the Euclidean distance between two profiles, divided by the largest distance in the protein, so the scale always runs from 0 to 1.
- **A white gap** separates two clusters, and the numbers along the top are the `cluster_id` values.
- **The marker beside each row** gives the peptide's dPF and call with the colors and fills of the profile figure. Here every row has one, the canonical peptides an open gray circle.

A cluster whose peptides are closer to each other than to the rest shows as a block on the diagonal that is lighter than the cells beside it.

## In a notebook, in a script

Both functions return a matplotlib `Figure`.

- **In a notebook** the figure is shown when the call is the last line of a cell. To show one from the middle of a cell or from a loop, pass it to `display()`.
- **In a script** save it: `figure.savefig("name.png", dpi=200)`, or `"name.pdf"` and `"name.svg"` for print.
- **To change it,** use the figure as any other: `figure.axes[0]` is the plot, so `figure.axes[0].set_title("...", loc="left")` replaces its title.

The figures do not go through `matplotlib.pyplot`, so nothing stays open after a loop over many proteins, and `plt.show()` does not show them.

## From a results folder

A run of the command leaves a folder and no Python object. `read_results()` reads the folder back, and both figure functions take what it returns. The numbers come from the folder's profile table, which holds the numbers a run in memory draws, so the figures are the same ([Results](Results#the-profile-table)). Save this as `from_folder.py`:

<!-- file: from_folder.py -->
```python
from proteoforge import plot, read_results

saved = read_results("results")
print(saved.config.condition_levels, saved.peptides.height, "peptides")
plot.peptide_profiles(saved, "PROT_B").savefig("PROT_B_from_folder.png", dpi=144)
```

```console
$ python from_folder.py
('control', 'treated') 15 peptides
$ ls PROT_B_*.png
PROT_B_from_folder.png
PROT_B_profiles.png
```

The folder is the one `proteoforge run` wrote in the Quick start; nothing is run again.

## Proteins it cannot draw

A protein that is not in the result is refused with the reason. `PROT_D` was left out of the run for having three peptides. Save this as `missing.py`:

<!-- file: missing.py -->
```python
from proteoforge import Config, ProteoForgeError, discover, plot

result = discover("peptides.csv", Config.from_yaml_path("config.yaml"))
for protein in ("PROT_D", "PROT_Z"):
    try:
        plot.peptide_profiles(result, protein)
    except ProteoForgeError as error:
        print(error)
```

```console
$ python missing.py 2> /dev/null
Protein 'PROT_D' was left out of the run: it has fewer than 4 peptides (min_peptides).
Protein 'PROT_Z' is not in the results.
```

A large protein is drawn, with less detail: lines and markers get thinner as the number of peptides grows, and above 60 peptides the cluster map counts the peptides instead of naming each row.

## Where next

- [Clusters and dPFs](Clusters-and-dPFs): the rules behind the colors.
- [API reference](API-Reference): the two signatures.
