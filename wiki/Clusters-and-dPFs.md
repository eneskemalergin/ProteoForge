# Clusters and dPFs

The discordance test looks at one peptide at a time. It cannot say that two discordant peptides of a protein moved together, or that a third peptide moved with them without reaching significance itself. Clustering answers that. A cluster with a discordant peptide in it becomes a differential proteoform (dPF) of its own, and the peptides of all other clusters stay in the canonical one, `dPF_0`.

The two steps use the same normalized intensities in different ways. The test asks whether a peptide's change differs from its siblings'; the clustering only asks which peptides look alike. A dPF needs both.

The examples start in the folder that the [Quick start](Quick-Start) leaves, and read its `results` folder.

## Peptides that look alike

Each peptide is reduced to its profile: the median of its normalized intensity over the samples of each condition, one number per condition. Two conditions give a profile of two numbers, five conditions one of five. The results folder keeps the profiles ([Results](Results#the-profile-table)).

Within a protein, the Euclidean distance between two profiles says how differently two peptides behave, and Ward linkage builds a tree from those distances: it joins the two closest peptides, then keeps joining the pair of groups whose union stays tightest, until one group is left. Every protein that is tested gets a tree, whether or not it has a discordant peptide. The one exception is a protein with fewer peptides than `cluster_min_peptides` (default 2): its peptides form one cluster.

## Where the tree is cut

A tree is not yet a set of clusters. `cut` in the config names the rule that cuts it, one of three.

**`elbow`** walks up the tree and looks at how far apart the groups are at each merge. Early merges join near neighbours and cost little; the cut goes where the cost starts to climb fastest, at the largest second difference of the merge distances. For a protein of four or more peptides that gives between 2 and the number of peptides minus 2 clusters, never one. `cluster_min_clusters` and `cluster_max_clusters` then bound the number: it is raised to the minimum and lowered to the maximum, and it never exceeds the number of peptides minus 1. With their defaults, 1 and no maximum, they change nothing.

**`hybrid_outlier`**, the default, starts from the elbow cut and then looks at each peptide's silhouette: a score from -1 to 1 that is high when the peptide is close to its own cluster and far from the next one. A peptide that scores below `hybrid_outlier_threshold` (default 0.05) does not belong where it was put, and gets a cluster of its own. That happens after the bounds were applied, so a protein can end up with more clusters than `cluster_max_clusters`.

**`fixed_count`** cuts every tree into `fixed_n_clusters` clusters (default 2), or into `cluster_min_clusters` when that is larger, and never into more clusters than the protein has peptides.

Because the elbow, with its default bounds, never gives one cluster to a protein of four or more peptides, a protein in which nothing happened is split as well. `PROT_C` has four peptides that only differ by noise, and two clusters:

```console
$ tail -n +2 results/peptides.tsv | cut -f 1,2,6,8,9 | sort -k 1,1 -k 4,4n | column -t
PROT_A  A2  true   1  1
PROT_A  A5  true   1  1
PROT_A  A1  false  2  0
PROT_A  A3  false  2  0
PROT_A  A4  false  2  0
PROT_A  A6  false  2  0
PROT_B  B3  true   1  -1
PROT_B  B1  false  2  0
PROT_B  B2  false  2  0
PROT_B  B4  false  2  0
PROT_B  B5  false  2  0
PROT_C  C1  false  1  0
PROT_C  C2  false  2  0
PROT_C  C3  false  2  0
PROT_C  C4  false  2  0
```

The columns are the protein, the peptide, the call, `cluster_id`, and `dpf_id`, sorted so that the peptides of a cluster sit together. Cluster numbers start at 1 in every protein and only tell the clusters of that protein apart.

A cluster alone is therefore not a finding. It becomes one through the next step.

## From clusters to dPFs

Each cluster of each protein gets its dPF from two facts: whether a discordant peptide is in it, and whether it holds more than one peptide.

```mermaid
flowchart LR
  C["a cluster of<br/>one protein"]
  C -- "no discordant peptide" --> Z(["dPF_0<br/>canonical"])
  C -- "a discordant peptide,<br/>several peptides" --> K(["dPF_1, dPF_2, ...<br/>numbered per protein"])
  C -- "a discordant peptide,<br/>alone in its cluster" --> S(["dPF_-1"])
  linkStyle default stroke:#8b949e
```
<p align="center"><sub><b>Figure 1.</b> The rule that gives one cluster its dPF. It is applied to every cluster of every protein, and the discordance test enters it at one point only: whether a discordant peptide is in the cluster.</sub></p>

- **`dPF_0`** is the canonical proteoform: all clusters without a discordant peptide, together. In the example, both clusters of `PROT_C` and the larger cluster of `PROT_A` and of `PROT_B`.
- **`dPF_1`, `dPF_2`, ...** are clusters of several peptides with at least one discordant peptide. They are numbered within the protein in the order of their cluster numbers. `A2` and `A5` are `dPF_1` of `PROT_A`.
- **`dPF_-1`** is a discordant peptide alone in its cluster, such as `B3`. The article behind ProteoForge keeps these apart from the dPFs for lack of evidence, and reads them as potential single-peptide PTMs.

Three things follow from the rule:

- **A peptide in a dPF need not be discordant.** One discordant peptide makes the whole cluster a dPF, and the others join it because they look like it. [Figures](Figures) marks the two kinds differently.
- **A discordant peptide is never in `dPF_0`,** and a peptide in `dPF_-1` is always discordant.
- **dPF numbers are per protein.** `dPF_1` of one protein has nothing to do with `dPF_1` of another.

## The cut changes the dPFs, not the calls

The discordance calls are made before any clustering, so no cut setting changes them. The dPFs follow the clusters. With one cluster per protein, every peptide of a protein with a call lands in its `dPF_1`:

<!-- file: one-cluster.yaml -->
```yaml
control_condition: control
conditions:
  control: [ctrl_1, ctrl_2, ctrl_3]
  treated: [treat_1, treat_2, treat_3]
input_is_log2: true
cut: fixed_count
fixed_n_clusters: 1
```

```console
$ proteoforge run peptides.csv --config one-cluster.yaml --out one-cluster 2> /dev/null
Wrote one-cluster: 3 proteins, 15 peptides, 3 discordant peptides.
$ column -t one-cluster/proteins.tsv
protein_id  n_peptides  n_discordant  n_clusters  n_dpf  n_singletons  is_differential
PROT_A      6           2             1           1      0             true
PROT_B      5           1             1           1      0             true
PROT_C      4           0             1           0      0             false
```

`PROT_A` now has one dPF of six peptides, of which two are discordant, and `B3` is no longer on its own.

## Where next

- [Results](Results): the columns `cluster_id`, `dpf_id`, `n_dpf`, `n_singletons`, and `is_differential`.
- [Figures](Figures): the clusters of one protein as a map of the distances.
- [Limits](Limits): what a dPF is evidence of.
