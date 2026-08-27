Diffusion Inverse Filtering for EEG Functional Connectivity
Research code and experiment outputs for Diffusion Inverse Filtering (DIF), a functional-network transformation designed to counteract spatial smoothing in sensor-level EEG connectivity matrices and improve downstream pattern recognition.
This repository accompanies:
> Y. Xu, S. Otsuka, and S. Nakagawa, “Diffusion Inverse Filtering: Enhancing Functional Connectivity-Based Pattern Recognition by Counteracting Spatial Smoothing,” *Brain Sciences*, vol. 16, no. 8, p. 869, 2026. [https://doi.org/10.3390/brainsci16080869](https://doi.org/10.3390/brainsci16080869)
The code supports the SEED and DREAMER emotion-EEG datasets, Pearson correlation coefficient (PCC) and phase-locking value (PLV) functional connectivity, electrode-retention experiments, and CNN-based classification. Included workbooks contain the reported SEED and DREAMER results.
Method overview
DIF models spatial smoothing with a Gaussian kernel constructed from the inter-electrode distance matrix. For an observed functional connectivity matrix (M), it computes a Tikhonov-regularized inverse kernel
[
P=(G^\top G+\lambda I)^{-1}G^\top
]
and applies the bilateral transformation
[
M_{\mathrm{DIF}}=PMP^\top.
]
The Gaussian scale (\sigma) can be estimated from the mean distance to each electrode’s (k) nearest neighbors. The regularization parameter (\lambda) can be selected using the included L-curve implementation. The repository also implements first-order and heat-kernel graph spectral filters as comparison methods.
The transformed matrices are intended as task-oriented functional-network representations. They should not automatically be interpreted as conventional PCC or PLV estimates with unchanged physiological meaning or bounds.
Repository structure
Path	Purpose
`main.py`	Walk-through of distance construction, L-curve optimization, DIF transformation, visualization, and evaluation setup
`spatial_filtering.py`	DIF, GSF-FO, and GSF-HK implementations
`optimization_l_curve.py`	L-curve selection of the DIF regularization parameter
`feature_engineering.py`	EEG filtering, windowed connectivity calculation, distance matrices, and electrode selection
`cnn_subnetworks_val_batch.py`	Batch evaluation for original and transformed subnetworks
`cnn_validation.py`	PyTorch training, cross-validation, hold-out validation, and SVM utilities
`models/`	LeNet-like and multiscale neural-network definitions
`utils/`	Dataset loading, file I/O, result export, and visualization helpers
`results_seed/`	SEED experiment workbooks
`results_dreamer/`	DREAMER experiment workbooks
`plotting/`	Aggregated plot-ready workbooks and plotting prompts
`publication/`	Published article and formatted citation text
Requirements
Python 3.12 is recommended. A CUDA-capable GPU is optional; PyTorch automatically uses CUDA when available and otherwise runs on the CPU.
Install the Python dependencies in a virtual environment:
```bash
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install numpy pandas scipy h5py matplotlib seaborn mne tqdm scikit-learn openpyxl torch
```
For a CUDA-enabled PyTorch build, follow the platform-specific installation command at pytorch.org.
Data preparation
The raw datasets are not redistributed. Obtain SEED and/or DREAMER from their respective providers and comply with their licenses and access terms.
The current loaders resolve `Research_Data` relative to the current working directory, specifically two directory levels above the project root. Run scripts from the repository root and arrange the data as follows:
```text
<workspace>/
├── Research_Data/
│   ├── SEED/
│   │   ├── original eeg/
│   │   │   ├── Preprocessed_EEG/sub1ex1.mat
│   │   │   └── Filtered_EEG/sub1ex1_Alpha_eeg.fif
│   │   ├── functional connectivity/
│   │   │   ├── pcc_h5/sub1ex1.h5
│   │   │   └── plv_h5/sub1ex1.h5
│   │   ├── labels/labels_seed.txt
│   │   └── electrode distribution/
│   │       └── biosemi64_62_channels_original_distribution.txt
│   └── DREAMER/
│       ├── original eeg/DREAMER.mat
│       ├── functional connectivity/
│       ├── labels/labels_dreamer.txt
│       └── electrode distribution/
│           └── biosemi64_14_channels_original_distribution.txt
└── projects/
    └── modeling_vce_inverse_diffusion/   # this repository
```
The loaders expect HDF5 connectivity files to contain frequency-band datasets named `alpha`, `beta`, and `gamma` (and optionally `delta` and `theta`). SEED recording identifiers use the form `sub<subject>ex<session>`, for example `sub1ex1`.
Quick start: apply DIF to one matrix
The core transformation accepts any square connectivity matrix and a matching square distance matrix:
```python
import numpy as np

from spatial_filtering import apply_diffusion_inverse_filtering

observed_fc = np.load("observed_fc.npy")        # shape: (N, N)
distance_matrix = np.load("distance_matrix.npy")  # shape: (N, N)

params = {
    "filter": "DIF",
    "sigma": "knn_median",
    "k": 3,
    "kernel_normalization": True,
    "lambda_reg": 0.018873918221350976,
    "lateral_mode": "bilateral",
}

transformed_fc = apply_diffusion_inverse_filtering(
    observed_fc,
    distance_matrix,
    params,
)
```
Use a distance matrix normalized in the same way as the matrices used to select (\lambda). `feature_engineering.normalize_matrix` is used by the repository’s full pipeline.
Select the regularization parameter
The development subset is used to construct a global average network before L-curve optimization:
```python
from optimization_l_curve import (
    data_preparation,
    optimization_4_diffusion_inverse_l_curve,
    plot_l_curve_diagnostics,
)

matrix, distance_matrix, filter_params, optimization_params = data_preparation(
    dataset_name="seed",
    feature_name="pcc",
    err=1.0,
)

_, diagnostics, sigma, lambda_reg = optimization_4_diffusion_inverse_l_curve(
    matrix,
    distance_matrix,
    filter_params,
    optimization_params,
)

print(f"sigma={sigma:.6g}, lambda={lambda_reg:.6g}")
plot_l_curve_diagnostics(diagnostics)
```
The values used in the supplied evaluation code are:
Dataset	`lambda_reg`
SEED	`0.018873918221350976`
DREAMER	`0.04175318936560404`
Reproduce the evaluation workflow
`main.py` provides an interactive, data-backed walk-through:
```bash
python main.py
```
To run a small SEED comparison before launching the complete experiment grid, call the two batch functions directly:
```python
from cnn_subnetworks_val_batch import (
    cnn_subnetworks_evaluation_batch_common,
    cnn_subnetworks_evaluation_batch_original_fns,
)

common = dict(
    dataset="seed",
    feature_cm="pcc",
    valid_type="cross_validation",
    network="LeNet5Modern",
    random_seed=42,
    stratified=True,
    shuffle=False,
    subject_range=range(6, 7),
    experiment_range=range(1, 2),
    selection_rate=0.3,
    save=False,
)

baseline = cnn_subnetworks_evaluation_batch_original_fns(**common)

dif = cnn_subnetworks_evaluation_batch_common(
    **common,
    projection_params={
        "source": "auto",
        "type": "3d_euclidean",
        "montage": "seed",
    },
    filtering_params={
        "filter": "DIF",
        "sigma": "knn_median",
        "k": 3,
        "kernel_normalization": True,
        "lambda_reg": 0.018873918221350976,
        "lateral_mode": "bilateral",
    },
    select_first=True,
    adaptive_selection=True,
    selection_creterion="avg",
)
```
Running `python cnn_subnetworks_val_batch.py` launches the full experiment framework over multiple datasets, retention rates, filters, subjects, sessions, and random seeds. It can take a long time; review `general_evaluation_framework()` before starting it.
When `save=True`, result workbooks are written below the current working directory, typically to `results_(stress_test)/` or `results_(stress_test)_original/`. Existing sheets are appended and then replaced with the combined table.
Experimental conventions
Frequency bands used as CNN input channels: alpha, beta, and gamma.
Connectivity measures: PCC and PLV; feature engineering also includes PLI, weighted PLI, and mutual information utilities.
Electrode-retention rates used by the main SEED experiments: `1.0`, `0.5`, `0.3`, `0.2`, and `0.1`.
Development/evaluation split in the supplied SEED workflow: subjects 1–5 for development and subjects 6–15 for evaluation.
Default classifier: `LeNet5Modern`, trained for 30 epochs with Adam and five-fold cross-validation.
Reported metrics: accuracy, weighted recall, weighted F1 score, and cross-entropy loss.
Reproducibility notes
Run commands from the project root because data paths depend on `os.getcwd()`.
`cnn_validation.set_seed()` fixes Python, NumPy, and PyTorch seeds and configures deterministic cuDNN behavior.
The included Excel files are experiment outputs, not required Python dependencies.
Dataset size and preprocessing choices can make complete reruns computationally expensive.
The repository does not include automated tests or a dependency lock file; record your Python and package versions for exact reproduction.
Citation
If this code or method contributes to your work, please cite:
```bibtex
@article{xu2026diffusion,
  author  = {Xu, Yuzeng and Otsuka, Sho and Nakagawa, Seiji},
  title   = {Diffusion Inverse Filtering: Enhancing Functional Connectivity-Based Pattern Recognition by Counteracting Spatial Smoothing},
  journal = {Brain Sciences},
  year    = {2026},
  volume  = {16},
  number  = {8},
  pages   = {869},
  doi     = {10.3390/brainsci16080869}
}
```
License
No software license is currently included in this repository. Unless a license is added, the source code remains under the copyright holder’s default rights. Dataset and article files may be subject to separate terms.
