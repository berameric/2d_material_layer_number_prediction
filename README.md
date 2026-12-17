# Layer number of 2D TMD flakes from optical microscope images

[![DOI](https://img.shields.io/badge/DOI-10.1088%2F1402--4896%2Faddd74-blue)](https://doi.org/10.1088/1402-4896/addd74)
[![Physica Scripta](https://img.shields.io/badge/Physica%20Scripta-100%2C%20075909%20(2025)-0b5394)](https://iopscience.iop.org/article/10.1088/1402-4896/addd74)
[![Open access](https://img.shields.io/badge/open%20access-CC%20BY%204.0-orange)](https://creativecommons.org/licenses/by/4.0/)

Code for the paper

> **A novel method to determine the layer number of 2D TMD materials based on optical microscopy and image processing**
> Bilal Bera Meriç, Ayşe Erol and Fahrettin Sarcan
> *Physica Scripta* **100**(7), 075909 · published 5 June 2025
> [doi:10.1088/1402-4896/addd74](https://doi.org/10.1088/1402-4896/addd74) ·
> [article](https://iopscience.iop.org/article/10.1088/1402-4896/addd74) ·
> [PDF](https://iopscience.iop.org/article/10.1088/1402-4896/addd74/pdf)

## About the paper

Two-dimensional transition metal dichalcogenides (TMDs) such as MoS₂, WSe₂ and
WS₂ change their electronic band structure, and with it their optical and
electronic properties, with the number of layers. Knowing the layer number of a
flake is therefore the first step for any optoelectronic application, but the
usual methods (Raman spectroscopy, atomic force microscopy, photoluminescence)
are slow and need dedicated instruments.

The paper proposes a fast method that needs only a **conventional reflecting
optical microscope** with a **CMOS camera**:

- For every pixel of a flake, the difference in **lightness and chromaticity**
  from the bare substrate is measured in the CIE **L\*u\*v\*** colour space
  (ΔL\*, Δu\*, Δv\*).
- A **random forest classifier** is trained on these differences, with the
  layer numbers of the training flake confirmed by **photoluminescence
  spectroscopy**, and then predicts the layer number on new, unknown flakes.

### Highlights

- Layer numbers from **monolayer to bulk** are determined with high accuracy
  for **MoS₂, WSe₂ and WS₂** flakes.
- **One flake is enough for training:** a single flake with regions of various
  layer numbers trains the model for a material/substrate combination, and the
  model is trained only once for that combination.
- **Robust to microscope settings:** because the features are measured relative
  to the substrate, accuracy stays high under different brightness, gain and
  other microscope configurations, and for different material/substrate
  combinations.
- **Faster and easier** than Raman, AFM or PL, and, unlike machine-learning or
  clustering methods in the literature, it does not need a large training set
  or retraining.

## What is in this repository

`training.py` is a small [Streamlit](https://streamlit.io) app that trains a model
for one material/substrate combination:

1. You upload optical microscope images of flakes and, for each one, a mask
   image in which the regions of known layer number are painted in fixed colours.
2. The app finds the substrate colour (the most common colour outside the
   painted regions), converts every pixel to CIE L\*u\*v\* (illuminant A) and
   computes ΔL\*, Δu\*, Δv\* against the substrate.
3. It trains a random forest on 80 % of the pixels and tests it on the other 20 %.
4. It shows the classification report and the confusion matrix, and lets you
   download the trained model.

## Installation

Python 3.9 or newer.

```bash
git clone https://github.com/berameric/2d_material_layer_number_prediction.git
cd 2d_material_layer_number_prediction
pip install -r requirements.txt
```

`packages.txt` lists the system package OpenCV needs (`libgl1`) for deployment on
Streamlit Community Cloud; on a normal desktop it is not needed.

## Usage

```bash
streamlit run training.py
```

The app opens in the browser.

1. Enter the **material** and **substrate** names (e.g. `MoS2` and `SiO2`). They
   are used for the output file names.
2. Upload the **masked images** and the **original images** (`.jpg` or `.png`).
   They are paired **in upload order**: the first mask belongs to the first
   original image, and so on, so upload them in the same order. A mask of a
   different size is matched by resizing the original image.
3. Press **Process Images**.

### Painting the masks

Copy the original image and paint each region of known layer number with its
colour. Every other pixel is treated as substrate, except pure white, which can
be used for areas that should be ignored. Colours are matched with a tolerance of
±10 per channel.

| Layers | Colour | RGB |
|---|---|---|
| 1 | blue | (0, 0, 254) |
| 2 | red | (254, 0, 0) |
| 3 | green | (0, 255, 3) |
| 4 | orange | (255, 156, 0) |
| 5 | purple | (200, 1, 254) |
| 6 | yellow | (255, 255, 0) |
| ignore | white | (255, 255, 255) |

### Output

- **Trained model**: *Download Model* saves `<material>-<substrate>.joblib`, a
  scikit-learn `RandomForestClassifier` that takes `[ΔL*, Δu*, Δv*]` per pixel and
  returns the layer number.
- **Dataset**: `<material>-<substrate>-dataset.csv` is written to the folder the
  app was started from, with one row per pixel (`delta_e_L`, `delta_e_u`,
  `delta_e_v`, `layer`).
- **Classification report** (precision, recall, F1 per layer number, plus feature
  importances) and a **confusion matrix** with per-class and overall accuracy.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{Meric2025LayerNumber,
  author  = {Meri{\c{c}}, Bilal Bera and Erol, Ay{\c{s}}e and Sarcan, Fahrettin},
  title   = {A novel method to determine the layer number of {2D} {TMD} materials
             based on optical microscopy and image processing},
  journal = {Physica Scripta},
  volume  = {100},
  number  = {7},
  pages   = {075909},
  year    = {2025},
  doi     = {10.1088/1402-4896/addd74}
}
```

GitHub also offers this citation under **Cite this repository** (from
`CITATION.cff`).

## Authors

- **Bilal Bera Meriç** · [ORCID 0009-0003-5042-5883](https://orcid.org/0009-0003-5042-5883)
- **Ayşe Erol** · [ORCID 0000-0003-4196-1791](https://orcid.org/0000-0003-4196-1791)
- **Fahrettin Sarcan** · [ORCID 0000-0002-8860-4321](https://orcid.org/0000-0002-8860-4321)

## Funding

This work was supported by the Scientific and Technological Research Council of
Turkey (TÜBİTAK, project 121F169) and the Scientific Research Projects
Coordination Unit of Istanbul University (project FBA-2023-39412).
