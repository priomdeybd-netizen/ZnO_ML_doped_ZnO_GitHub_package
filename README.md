# Composition-only machine learning for band gaps of doped ZnO

Code, results and benchmark data for the manuscript "Composition-only machine learning for band gaps of doped ZnO: accuracy, stress tests and a literature benchmark".

Authors: Priom Dey (corresponding), Avro Talukder, Yuvraj Roy. Department of Chemistry, Shahjalal University of Science and Technology, Sylhet, Bangladesh.

## Contents

| Path | What it is |
| --- | --- |
| `notebooks/ZnO_ML_Photocatalyst_Colab_v3.ipynb` | Full pipeline (Google Colab): data, features, six models, tuning, stress tests, conformal intervals, SHAP, dopant screening, bootstrap ensemble |
| `notebooks/ZnO_PartG_literature_validation.ipynb` | Literature benchmark: tests the saved model on 54 published doped-ZnO band gaps, plus trivial baselines |
| `data/literature_doped_ZnO.csv` | The benchmark: 54 values from 20 papers, 12 dopants, with DOI, method, form and a confidence flag |
| `results/main_run/` | Output of the full pipeline: tables, figures (PNG and PDF), saved model (`zno_bandgap_model.joblib`), `results_summary.json` |
| `results/partG_literature_validation/` | Output of the benchmark notebook: predictions, per-dopant errors, baselines, series directions, sensitivity, figure |

## How to reproduce

1. Open `notebooks/ZnO_ML_Photocatalyst_Colab_v3.ipynb` in Google Colab and choose Runtime, Run all (about 30 min on a free CPU runtime; set `FAST_MODE = True` for a short test). Random seed 42.
2. Open `notebooks/ZnO_PartG_literature_validation.ipynb`, run it, and upload `results/main_run/zno_bandgap_model.joblib` (or the zipped results) and `data/literature_doped_ZnO.csv` when asked.

Environment of the reported run (Google Colab): Python 3.13, numpy 2.4.6, pandas 2.2.3, scipy 1.18.1, scikit-learn 1.6.1, xgboost 3.4.1, shap 0.54.1, matminer 0.10.1, pymatgen 2026.10.24.

## Notes on provenance

- Training data: the Matbench `matbench_expt_gap` set (Zhuo et al., J. Phys. Chem. Lett. 2018; Dunn et al., npj Comput. Mater. 2020), loaded through matminer. It is not redistributed here.
- The results in `results/main_run/` were produced with an earlier revision of the full notebook (v2). The v3 notebook differs only in (a) anchoring the "anchored gap" column to the accepted ZnO value of 3.37 eV, because pure ZnO is not in the training data (the column is empty in `screening_all_candidates_with_bootstrap.csv`), and (b) an upload prompt in the literature cell. All other numbers are unchanged by design; rerun v3 to regenerate the column.
- The benchmark values were read from the cited papers by a page-reading tool and by the authors; each row carries a `confidence` flag. Check each value against its source before reusing it.
- Two benchmark entries are arXiv preprints without a DOI.

## License

Code (notebooks): MIT, see `LICENSE`. The compiled benchmark table `data/literature_doped_ZnO.csv` is a collection of facts from the cited papers; please cite the manuscript and the original sources when reusing it.

## How to cite

Add the Zenodo DOI here once the release is archived.
