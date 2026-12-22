# SNP-FEFL: Self-Supervised Feature-Enhanced Few-Shot Learning for Identifying Key Disease-Associated SNPs

Official source code repository for:

> **"SNP-FEFL: Self-Supervised Feature-Enhanced Few-Shot Learning for Identifying Key Disease-Associated SNPs"**
> Shicheng Ma, Guanglei Yu, Wenshou Wu, Haifeng Xu, Xuehua Bi\*, and Linlin Zhang\*
> Repository: https://github.com/LabBioMedCoder/SNP-FEFL


<img width="9624" height="4396" alt="framework" src="https://github.com/user-attachments/assets/f65b1a7d-f769-49b7-a7af-db3f25fa899b" />
SNP-FEFL is a self-supervised, feature-enhanced few-shot learning framework for genotype-based phenotype prediction and key-SNP prioritization under limited supervision. Starting from high-dimensional single-nucleotide polymorphism (SNP) data, it applies relatedness filtering, autosomal linkage-disequilibrium (LD) pruning, principal-component (PC) stratification control, and variance-based SNP selection on the training split, then learns robust representations with a masked contrastive autoencoder that jointly optimizes masked-genotype reconstruction and contrastive learning. A frozen prototypical network with within-class mixup-augmented class prototypes performs disease phenotype prediction under episodic *K*-shot evaluation, while SNP-level Gradient×Input attribution combined with stability selection ranks candidate loci. Evaluated on the ADNI cohort, the framework attenuates ancestry confounding introduced by unadjusted models, and its LD-pruned stability selection highlights established Alzheimer's disease-associated loci, with unreplicated signals conservatively reported as exploratory candidates requiring external multi-ancestry validation.


## Installation

Create a Python 3.10+ environment and install dependencies:


git clone https://github.com/LabBioMedCoder/SNP-FEFL.git
cd SNP-FEFL
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

```
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.10.0
scikit-learn>=1.3.0
torch>=2.1.0
matplotlib>=3.7.0
openpyxl>=3.1.0
pandas-plink>=2.2.9
```


##  Encode raw Illumina reports into 0/1/2 dosage CSVs
```
python encode.py
```
Parses the raw Illumina report files and converts the raw allele calls into a numeric dosage matrix. Each genotype is encoded as 0, 1, or 2, with missing calls left as missing values, and the result is written as per-chromosome CSV files that all downstream steps read from.


##  Autosomal QC genotype matrix
```
python pipeline.py
```
Merges per-sample dosage CSVs with phenotype labels, applies variant-level quality control, restricts variants to autosomes, and saves the prepared genotype matrix


## Kinship filtering, genome-wide PCA
```
python experiments/audit.py
```
Audits the cohort for population structure and sample relatedness. Genome-wide PCA is computed to summarize ancestry axes, and kinship inference is used to detect related individuals, which are then removed so that downstream analyses use an unrelated sample set. 


## Ancestry-stratified  and cross-phase transfer tests
```
python experiments/phase.py
```
Checks how robust the predictions are to ancestry composition and to study-phase differences. Models are evaluated within ancestry strata and transferred across phases/cohort subsets, revealing whether performance gains hold independently of the population structure present in the training data.


## stability selection
```
python experiments/selection.py
```
Ranks candidate loci by stability selection. Feature importance is aggregated over many resampled subsets, and SNPs that are consistently selected across resamples are reported as high-confidence candidates, separating them from unstable, exploratory signals.

## Run core benchmarks, ablations, and SNP selection
```
python experiments/snpmodel.py
```
It reproduces the core benchmark comparisons, the ablation studies, and the final SNP prioritization in one run, writing the corresponding metrics tables and figures.



```bibtex
@article{ma2026snpfefl,
  title   = {SNP-FEFL: Self-Supervised Feature-Enhanced Few-Shot Learning for Identifying Key Disease-Associated SNPs},
  author  = {Ma, Shicheng and Yu, Guanglei and Wu, Wenshou and Xu, Haifeng and Bi, Xuehua and Zhang, Linlin},
  journal = {Frontiers in Genetics},
  year    = {2026},
  url     = {https://github.com/LabBioMedCoder/SNP-FEFL}
}
```

## License

This project is released under the [MIT License](LICENSE).
