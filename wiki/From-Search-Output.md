# From search output

A search engine reports what it measured: a row for each precursor, which is a peptide at one charge state, an empty cell wherever nothing was measured, and raw intensities. ProteoForge reads a row for every peptide in every sample, with no empty cell. Three steps lie between the two: precursors become peptides, the gaps are marked, and the gaps are filled. ProteoForge reads no search-engine format and fills no gap itself, so the steps are yours, and how the precursors are joined and the gaps filled changes the result.

## A report

Save this as `report.csv`. It holds the Quick start's peptides as a search engine might report them: raw intensities, four peptides at two charge states, and empty cells for two peptides. `B3` was found in no treated sample, and `A4` was missed in `ctrl_2`.

<!-- file: report.csv -->
```text
protein,sequence,charge,ctrl_1,ctrl_2,ctrl_3,treat_1,treat_2,treat_3
PROT_A,A1,2,65727784,67575643,63050304,62614784,60902580,71925500
PROT_A,A2,2,7330229,7031626,7229312,14458623,14762429,14559191
PROT_A,A2,3,3141527,3013554,3098276,6196553,6326755,6239653
PROT_A,A3,2,4621725,4919226,4885247,5272296,4751659,4589800
PROT_A,A4,2,25079409,,26509387,29009056,29618598,26693775
PROT_A,A5,2,11380022,13533203,13627334,24734133,26509387,24057777
PROT_A,A6,2,65067186,63287920,62850759,65519764,53588750,58641832
PROT_A,A6,3,27885937,27123394,26936039,28079899,22966607,25132214
PROT_B,B1,2,21984753,22446700,20090359,18744968,21383579,18486900
PROT_B,B2,2,6719861,5534417,6269852,6313462,5729588,6313462
PROT_B,B3,2,23488102,22688011,26242955,,,
PROT_B,B3,3,10066330,9723433,11246981,,,
PROT_B,B4,2,3200798,3526975,3290784,3859547,3430530,3290784
PROT_B,B5,2,41597688,43064627,47125350,43665787,41887023,46476561
PROT_C,C1,2,5555275,5791184,6606372,6745186,5632823,5593915
PROT_C,C1,3,2380832,2481936,2831302,2890794,2414067,2397392
PROT_C,C2,2,50859008,53018775,44583298,49812345,47783195,45205657
PROT_C,C3,2,5057525,5199711,5496188,4953442,5729588,6140820
PROT_C,C4,2,13346887,11301414,13254694,13163137,11068835,12281641
PROT_D,D1,2,17489673,19006638,18875349,17129741,17248888,19006638
PROT_D,D2,2,6719861,7302707,6446122,7881288,7612822,6719861
PROT_D,D3,2,33092478,36212890,38543921,32411445,34259482,36212890
```

Search engines name these columns their own way and write many more. The three that matter here are the protein, the peptide, and the charge, beside one column of intensities per sample.

## To the input table

Save this as `to_input.py`. It takes the three steps in order:

<!-- file: to_input.py -->
```python
import numpy as np
import polars as pl

conditions = {
    "control": ["ctrl_1", "ctrl_2", "ctrl_3"],
    "treated": ["treat_1", "treat_2", "treat_3"],
}
condition_of = {sample: name for name, samples in conditions.items() for sample in samples}

# 1. Precursors become peptides: the precursors of a peptide are summed in
#    each sample. A peptide with no precursor measured in a sample is a gap.
report = pl.read_csv("report.csv")
precursors = report.unpivot(
    on=list(condition_of),
    index=["protein", "sequence", "charge"],
    variable_name="sample_id",
    value_name="intensity",
)
peptides = (
    precursors.group_by("protein", "sequence", "sample_id")
    .agg(
        pl.col("intensity").sum().alias("total"),
        pl.col("intensity").is_not_null().any().alias("measured"),
    )
    .select(
        pl.col("protein").alias("protein_id"),
        pl.col("sequence").alias("peptide_id"),
        "sample_id",
        log2=pl.when("measured").then(pl.col("total").cast(pl.Float64).log(base=2)),
    )
    .sort("protein_id", "peptide_id", "sample_id")
)

# 2. Each gap is marked: missing from every sample of its condition, or
#    missing among measured replicates.
condition = pl.col("sample_id").replace_strict(condition_of)
group = ["protein_id", "peptide_id", condition]
missing = pl.col("log2").is_null()
marked = peptides.with_columns(
    is_real=~missing,
    is_complete_missing=missing.all().over(group),
)

# 3. Each gap is filled. A peptide absent from a whole condition gets a value
#    drawn around 2 below the lowest log2 intensity of its sample, with a
#    spread of 0.3; a single gap gets the mean of the peptide's measured
#    replicates in its condition.
rng = np.random.default_rng(7)
draws = pl.Series(rng.normal(0.0, 0.3, size=marked.height))
filled = marked.with_columns(
    intensity=pl.when("is_real")
    .then(pl.col("log2"))
    .when("is_complete_missing")
    .then(pl.col("log2").min().over("sample_id") - 2.0 + draws)
    .otherwise(pl.col("log2").mean().over(group))
)
filled.select(
    "protein_id", "peptide_id", "sample_id", "intensity", "is_real", "is_complete_missing"
).write_csv("input.csv", float_precision=2)
```

```console
$ python to_input.py
$ head -n 3 input.csv
protein_id,peptide_id,sample_id,intensity,is_real,is_complete_missing
PROT_A,A1,ctrl_1,25.97,true,false
PROT_A,A1,ctrl_2,26.01,true,false
$ grep ',false,' input.csv
PROT_A,A4,ctrl_2,24.62,false,false
PROT_B,B3,treat_1,19.52,false,true
PROT_B,B3,treat_2,19.73,false,true
PROT_B,B3,treat_3,19.82,false,true
```

- **Precursors become peptides** by the sum of their intensities in each sample. The sum is one choice; the most intense precursor is another. A peptide with no precursor measured in a sample is a gap.
- **Each gap is marked** before it is filled, in the two columns that the weighted model reads ([Imputation and weights](Imputation-and-Weights#saying-which-values-were-imputed)). `is_real` is false for every filled value, and `is_complete_missing` is true where the peptide is missing from every sample of its condition, as `B3` is in the treated samples.
- **Each gap is filled.** A peptide missing from a whole condition gets values drawn around 2 below the lowest log2 intensity of each sample, with a spread of 0.3. A single gap gets the mean of the peptide's measured replicates in its condition.

The article's analyses filled the first kind of gap with values drawn from a normal distribution derived from the 0.1 percentile of the observed intensities and shifted down by two, and the second kind by k-nearest neighbours ([Ergin et al. 2026](https://doi.org/10.1021/acs.jproteome.5c01235)). To keep the example short, the script draws below each sample's lowest value and uses the mean in place of nearest neighbours. The seed of the random draws is fixed, so the filled table comes out the same every time.

The script writes log2 values, so the config says so:

<!-- file: input.yaml -->
```yaml
control_condition: control
conditions:
  control: [ctrl_1, ctrl_2, ctrl_3]
  treated: [treat_1, treat_2, treat_3]
input_is_log2: true
```

```console
$ proteoforge run input.csv --config input.yaml --out from-report 2> /dev/null
Wrote from-report: 3 proteins, 15 peptides, 1 discordant peptides.
$ awk -F '\t' '$2 ~ /^(A2|A5|B3)$/ { printf "%s %.1e %s\n", $2, $5, $6 }' from-report/peptides.tsv
A2 1.2e-02 false
A5 4.6e-02 false
B3 1.2e-99 true
```

## What the filling changed

`PROT_D` is left out for its three peptides, as in the Quick start. `B3` is called, more strongly than in the Quick start (1.2e-99 against 1.1e-78): its filled values lie about 5 below its control values, where its measured ones lay 2 below. `A2` and `A5` are no longer called, although every value they have is the Quick start's.

The cause is the normalization, not the test. The three low values of `B3` widen the spread of each treated sample over the 15 tested peptides, from about 1.45 to about 1.8. Each sample is divided by its own spread, so every other treated value moves by an amount that depends on its intensity. The four unchanged peptides of `PROT_A` now change by -0.22 to +0.35 in their median normalized values, where in the Quick start they changed by -0.04 to +0.09. Against siblings that no longer change alike, the test no longer finds the rise of `A2` and `A5` significant: their adjusted p-values are 0.012 and 0.046. In a table of thousands of peptides one filled peptide hardly moves a sample's spread; many can ([Limits](Limits#the-table)).

The filling is part of the analysis. Run the table with another choice of filling as well, and compare the calls before you rely on either.

## Where next

- [Imputation and weights](Imputation-and-Weights): what the weighted model does with the two marks.
- [Input table](Input-Table): the rules the input table has to meet.
- [Limits](Limits): how far the calls depend on the filling.
