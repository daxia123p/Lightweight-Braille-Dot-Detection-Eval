# Datasets & Third-Party Attribution

**Notice:** This repository does not redistribute any third-party raw image datasets. We provide only our derived zero-leakage sheet split and coordinate manifests (**manifests/*.json**) and standalone evaluation scripts. All original images and ground-truth annotations belong to their respective authors and remain governed by their original licenses.

To reproduce all benchmarks, please download the two publicly available datasets directly from their official repositories and place them under a local **data/** directory as follows:

```
data/
├── dsbi/        # Downloaded from https://github.com/yeluo1994/DSBI
└── angelina/    # Downloaded from https://github.com/IlyaOvodov/AngelinaDataset
```
## DSBI (Double-Sided Braille Image Dataset)

  - **Official Repository:** https://github.com/yeluo1994/DSBI
  
  - **Usage in Our Work:** Clean-recto zero-leakage sheet-grouped split (110 valid recto sheets: 77 train / 17 val / 16 test), defined in **manifests/dsbi_clean_recto_manifest.json**.
  
  - **Required Citation:**

    Li, R.; Liu, H.; Wang, X.; Qian, Y. DSBI: Double-Sided Braille Image Dataset and Algorithm Evaluation for Braille Dots Detection. In Proceedings of the 2018 2nd International Conference on Video and Image Processing (ICVIP 2018), Hong Kong, China, 29–31 December 2018; ACM: New York, NY, USA, 2018; pp. 65–69. https://doi.org/10.1145/3301506.3301532

## Angelina Braille Images Dataset (v1.1)

  - **Official Repository:** https://github.com/IlyaOvodov/AngelinaDataset
  
  - **Usage in Our Work:** Out-of-domain handheld smartphone evaluation on **books/val.txt** (43 book photos, **manifests/angelina_photo_manifest.json**) and **uploaded/test.txt** (50 user-uploaded photos, **manifests/angelina_uploaded_50photos_manifest.json**).
  
  - **Required Citation:**

    Ovodov, I.G. Optical Braille Recognition Using Object Detection Neural Network. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV) Workshops, Montreal, QC, Canada, 11–17 October 2021; IEEE: Piscataway, NJ, USA, 2021; pp. 1741–1748. https://doi.org/10.1109/ICCVW54120.2021.00200

# Scope of Release & Intellectual Property Notice

Per institutional intellectual-property constraints, this repository publicly releases compiled standalone TorchScript checkpoints, dataset split/coordinate manifests, evaluation scripts, and certified benchmark JSON logs sufficient for independent verification of all reported metrics. Internal model-definition and training source files remain closed.
