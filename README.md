# HARPE: Hierarchical Relational Learning for Prototype-Guided Incomplete Multi-View Clustering

Official code for the AAAI 2027 paper **HARPE: Hierarchical Relational Learning for Prototype-Guided Incomplete Multi-View Clustering**.

## Datasets

Datasets are available at [Awesome Multi-View Learning Datasets](https://github.com/JethroJames/Awesome-Multi-View-Learning-Datasets). Place the downloaded MATLAB (.mat) files in a `Dataset/` directory at the repository root. The loader expects `animal.mat`, `Digit4k.mat`, `100leaves.mat`, and `ALOI_100_7.mat` for the datasets listed below.

## Implementation Details

- **Environment** — PyTorch 2.11.0 and CUDA 13.0.
- **Training** — We tested each dataset at 10%, 30%, 50%, and 70% missing rates. We pretrained for 200 epochs at a learning rate of 0.0005, then fine-tuned for 100 epochs at 0.00001. Both stages used a batch size of 512.
- **Method** — We used 10 nearest neighbors, a shared-neighbor threshold of 0.3, and a temperature of 1. We built the reference vector from 20 samples.
- **Loss weights** — Both α and β were 10⁻⁴ for Animal, Digit4k, and 100Leaves, and 10⁻⁵ for ALOI_100.

## Usage

Install [PyTorch](https://pytorch.org/get-started/locally/) for your platform, then install the remaining dependencies.

```bash
python -m pip install numpy scipy scikit-learn h5py tqdm
```

Run from the repository root. The example selects the paper's objective settings for Animal at a missing rate of 0.5.

```bash
python code/main.py --dataset_name Animal --missrate 0.5 --snn_k 10 --snn_threshold 0.3 --tau 1 --rank_ref_samples 20 --para_loss 1e-4 1e-4
```

Use `--dataset_name Digit4k` or `--dataset_name Leaves100` for the other datasets with the same loss weights. For ALOI_100, pass `--dataset_name ALOI_100 --para_loss 1e-5 1e-5`. Run `python code/main.py --help` for all options.
