# Differences from the article

ProteoForge exists three times: as the method described in the article ([Ergin et al. 2026](https://doi.org/10.1021/acs.jproteome.5c01235)), as the analysis code that produced the article's results ([LangeLab/ProteoForge_Analysis](https://github.com/LangeLab/ProteoForge_Analysis)), and as this package, a reimplementation that is maintained. The three share their steps and differ in details that change numbers.

| Topic                  | Article               | Analysis code | Package               |
| ---------------------- | --------------------- | ------------- | --------------------- |
| Second correction step | one value per protein | every peptide | every peptide         |
| Default model          | RLM                   | `wls`         | `rlm`                 |
| Models                 | five compared         | five          | two                   |
| Robust scale           | not stated            | MAD           | Huber's proposal 2    |
| Centering              | control or grand mean | control       | control or grand mean |
| Cut rules              | `hybrid_outlier_cut`  | five          | three                 |

## The second correction step

The article describes the correction as two stages: Bonferroni within each protein, then "the minimum Bonferroni-adjusted p-value per protein" taken forward and adjusted with Benjamini-Hochberg across proteins. That makes the second family one value per protein.

The analysis code and the package do something else in the second stage. They apply Benjamini-Hochberg to the within-protein value of every peptide, so the second family has as many members as there are tested peptides ([Discordance](Discordance#from-p-value-to-call)). The package follows the code here, not the text.

The article names three strategies: the two-stage default, a single global adjustment, and a protein-only one. The package has all three through its two settings: the default, `correction_within: none`, and `correction_global: none` ([Configuration](Configuration#correction)).

## The model

- **Default.** The article presents RLM as its main model, and the package defaults to it. The analysis code defaults to `wls`, so a call of that code without a model name does not reproduce the article's main analysis.
- **Choice.** Supplementary Note 1 of the article compares ordinary and weighted least squares, a Gaussian GLM, median quantile regression, and RLM, and the analysis code fits those five. The package has `rlm` and `wls`.
- **The robust scale.** RLM needs an estimate of the noise that outliers do not inflate. The package uses Huber's proposal 2. The analysis code, as published, calls the RLM of statsmodels with its default scale estimate, the median absolute deviation. The article gives the Huber tuning constant, 1.345, and does not say which scale estimate was used. The two estimates give different p-values on the same data.

## The WLS weights

The three imputation weights of the package, 1, 0.5, and 1e-05, are the article's ([Imputation and weights](Imputation-and-Weights#what-wls-does-with-it)). In Supplementary Note 1, the first two experiments fit WLS and the GLM with a mix: 0.90 of the imputation weight and 0.10 of a second weight that penalizes peptides of high technical variance. The third experiment compares five weighting strategies, the imputation weights alone among them. The package applies the imputation weights alone. A different scheme, the article's mix included, can be computed outside and passed as a `weight` column.

## Centering without a control

The article describes two centerings: on the control, and on the grand mean for a design without a control. The analysis code has the first only. The package has both ([Configuration](Configuration#centering)).

The package defines the grand mean as the mean of the peptide's condition means. The article's wording is "the peptide-level mean across all conditions". The two are the same number when every condition has the same number of samples.

## Clusters

- **The rules.** The article's default, `hybrid_outlier_cut`, is the package's default, `hybrid_outlier`. The analysis code has five rules to choose from; the package has three of them. Its `elbow` is the code's `dendrogram_cut`, and its `fixed_count` is the code's `fixed_cut`. The code's `balanced_cut` and its `dynamic_cut`, which runs the dynamicTreeCut algorithm, are not in the package.
- **An old name.** Versions of the package before 0.1.0 called the elbow rule `dynamic_tree`. It was the same rule, and never the dynamicTreeCut algorithm.

## What is the same

The four steps and their order; the model with its peptide-by-condition interaction; the Huber constant of 1.345; Bonferroni within the protein and the Benjamini-Hochberg procedure as the second step, though not the values it is applied to; the threshold of 0.001 on the adjusted p-value; the minimum of four peptides per protein; Ward linkage on Euclidean distances; and the three kinds of dPF.

The licenses differ too: the analysis code is under CC BY-NC 4.0, the package under MIT.

## Where next

- [Limits](Limits): what holds for the package as it is.
- [Configuration](Configuration): the settings that select the article's alternatives.
