# SNP-FEFL

Official codebase for "SNP-FEFL: Self-Supervised Feature-Enhanced Few-Shot Learning for Identifying Key Disease-Associated SNPs".

> **Note:** Individual-level ADNI genotype and clinical data are controlled-access and cannot be redistributed. Please request access via [ADNI IDA](https://adni.loni.usc.edu) and place the files under `./data/` (or override paths via `config.py` / `SNP_FEFL_DATA_DIR`).


```bash
git clone [https://github.com/LabBioMedCoder/SNP-FEFL.git](https://github.com/LabBioMedCoder/SNP-FEFL.git)
cd SNP-FEFL
pip install -r requirements.txt

python preprocessing/encode_illumina_dosage.py
python preprocessing/snp_fewshot_pipeline.py

python experiment/all.py

@article{ma2026snpfefl,
  title   = {SNP-FEFL: Self-Supervised Feature-Enhanced Few-Shot Learning for Identifying Key Disease-Associated SNPs},
  author  = {Ma, Shicheng and Yu, Guanglei and Wu, Wenshou and Xu, Haifeng and Bi, Xuehua and Zhang, Linlin},
  journal = {Frontiers in Bioinformatics},
  year    = {2026},
  note    = {Code available at \url{[https://github.com/LabBioMedCoder/SNP-FEFL](https://github.com/LabBioMedCoder/SNP-FEFL)}}
}

## License

This project is released under the [MIT License](LICENSE).
