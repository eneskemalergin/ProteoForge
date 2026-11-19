# ProteoForge

ProteoForge finds differential proteoforms in bottom-up proteomics data. Protein by protein, it tests which peptides change between conditions differently from the other peptides of the same protein, groups the peptides that behave alike, and reports the groups that left the rest of their protein as differential proteoforms (dPFs).

It starts from a quantified peptide table: it does not search spectra, identify peptides, or quantify them. And it does not fill in missing values. It takes an imputed table, and its two models treat one differently: the robust model is not told which values were imputed and limits the weight of any value that lies far from the fit, and the weighted model weights each value by whether it was measured.

<p align="center">
  <img alt="Line plot of the six peptides of one protein across control and treated. Four gray lines stay near zero; two blue lines with filled markers rise together and are labelled dPF_1." src="https://github.com/eneskemalergin/ProteoForge/wiki/assets/plot-profiles-prot-a.png" width="760">
</p>
<p align="center"><sub><b>Figure 1.</b> One protein of the <a href="Quick-Start">Quick start</a> example. Four peptides keep their level between the conditions, and two rise together: discordant with their siblings, alike among themselves, and so a differential proteoform.</sub></p>

## At a glance

- **One question per peptide:** did it change the way its siblings did? The test is a linear model with a peptide-by-condition interaction, fit robustly by default ([Discordance](Discordance)).
- **Three kinds of result:** `dPF_0`, the canonical proteoform; `dPF_1`, `dPF_2`, and so on, a group of peptides with a discordant one among them; and `dPF_-1`, a discordant peptide on its own ([Clusters and dPFs](Clusters-and-dPFs)).
- **Two ways to treat an imputed table:** the robust model down-weights outlying values, whatever their origin, and the weighted model takes your word for which values were imputed ([Imputation and weights](Imputation-and-Weights)).
- **One command or one call:** `proteoforge run peptides.csv --config config.yaml --out results`, or `discover()` in Python ([Running](Running)).
- **A results folder that explains itself:** the calls and dPFs of every peptide and protein, where each peptide stands in each condition, the config, and a record of the run ([Results](Results)).

## Where to start

- New to the tool: [Installation](Installation), then the [Quick start](Quick-Start), which runs a table of 18 peptides from start to finish.
- Preparing your own data: [Input table](Input-Table), [Imputation and weights](Imputation-and-Weights), and [From search output](From-Search-Output), which takes a search engine's report to an input table.
- Reading a result: [Results](Results), then [Figures](Figures).
- Deciding on settings: [Configuration](Configuration).
- Before relying on a result: [Limits](Limits).
- Coming from the article or its code: [Differences from the article](Differences-from-the-Article).

## The article

The method is described in:

> Ergin, E. K.; Conrrero, A.; Ferguson, K. M.; Lange, P. F. ProteoForge: An Imputation-Aware Framework for Differential Proteoform Discovery in Bottom-Up Proteomics. *J. Proteome Res.* **2026**, *25* (7), 3384-3398. <https://doi.org/10.1021/acs.jproteome.5c01235>

Please cite it when you use ProteoForge. The package is a maintained reimplementation of the article's analysis code, and the two are not identical in every detail ([Differences from the article](Differences-from-the-Article)).
