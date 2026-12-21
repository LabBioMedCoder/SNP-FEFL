# SNP-FEFL: Self-Supervised Feature-Enhanced Few-Shot Learning for Identifying Key Disease-Associated SNPs

Official source code repository for:

> **"SNP-FEFL: Self-Supervised Feature-Enhanced Few-Shot Learning for Identifying Key Disease-Associated SNPs"**
> Shicheng Ma, Guanglei Yu, Wenshou Wu, Haifeng Xu, Xuehua Bi\*, and Linlin Zhang\*
> Repository: https://github.com/LabBioMedCoder/SNP-FEFL


## Installation

Create a Python 3.10+ environment and install dependencies:


git clone https://github.com/LabBioMedCoder/SNP-FEFL.git
cd SNP-FEFL
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt


##  Encode raw Illumina reports into 0/1/2 dosage CSVs
python encode.py

##  QC
python pipeline.py

## Kinship filtering, genome-wide PCA
python experiments/audit.py

## benchmarks, ablations
python experiments/ablations.py 

## Ancestry-stratified  and cross-phase transfer tests
python experiments/phase.py

## stability selection
python experiments/selection.py

## Run core benchmarks, ablations, and SNP selection
python experiments/snpmodel.py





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
