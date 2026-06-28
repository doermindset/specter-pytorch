# Specter training and evaluation

This repository is the final project for the [Advanced Programming for AI](https://www.corsi.univr.it/?ent=cs&id=1355&menu=studiare&tab=insegnamenti&codiceCs=S84R&codins=4S013605&crediti=6.0&aa=2026/2027&lang=en) course in the Artificial Intelligence master's program at the University of Verona.

This repository trains and evaluates scientific-paper embedding models on SPECTER-style triplets and SciDocs MAG/MeSH classification data.

The main workflows are:

- train SPECTER-style triplet models
- train SciCSE with an InfoNCE objective
- export paper embeddings for SciDocs then run MAG/MeSH classification
- run t-SNE, and DBSCAN analysis

## Repository layout

```text
config/    Training and evaluation constants.
datasets/  PyTorch datasets for SPECTER, custom SciCSE, and SciDocs metadata.
eval/      Embedding export, classification, t-SNE, and DBSCAN scripts.
losses/    Triplet, dropout-consistency, and InfoNCE losses.
models/    SciBERT, SPECTER, SciCSE, SPECTER2, and SciNCL wrappers.
train/     Training entry points.
utils/     Dataset conversion, SciCSE dataset creation, sampling, training helpers.
setup.sh   Environment and data bootstrap script.
```

## Setup

The setup script creates `.venv`, installs Python requirements, downloads the legacy SPECTER train/val pickles, converts them, downloads SciDocs, and creates small sample files.

```bash
bash setup.sh
```

Important notes:

- The script assumes Linux with `python3`, and `wget`.
- It downloads about 19 GB for the legacy SPECTER train/val pickles.
- It installs CUDA-oriented packages: PyTorch from the CUDA 12.9 index and `cuml-cu12`.
- If you do not have an NVIDIA GPU, adjust the PyTorch and cuML install lines in `setup.sh`.

Activate the environment after setup:

```bash
source .venv/bin/activate
```

## Data files

SPECTER training files:

```text
data/train_converted.pkl
data/val_converted.pkl
```

These are the files used in SPECTER paper for training and validation, but we converted them to plain dicts to avoid the deprecated library `allennlp`.

Sample files for training and evaluating specter can be created with:

```bash
python utils/make_sample_data.py --n 100
```

For creating the dataset for SciCSE training run:

```bash
python utils/create_scicse_dataset.py --input data/train_converted.pkl --output data/train_scicse.pkl
python utils/create_scicse_dataset.py --input data/val_converted.pkl --output data/val_scicse.pkl
```

SciDocs evaluation:

```text
data/scidocs/mag/train.csv
data/scidocs/mag/val.csv
data/scidocs/mag/test.csv
data/scidocs/mesh/train.csv
data/scidocs/mesh/val.csv
data/scidocs/mesh/test.csv
data/scidocs/paper_metadata_mag_mesh.json
```

## Training

### SPECTER

```bash
python train/train.py --model specter
```

Resume from an intermediate checkpoint:

```bash
python train/train.py --model specter --resume checkpoints/specter_step_100000.ckpt
```

Supported `--model` values:

- `specter`
- `specter_bert`

### SPECTER with dropout loss

```bash
python train/train_dropout_consistency.py
```

Resume:

```bash
python train/train_dropout_consistency.py --resume checkpoints/specter_dropout_l2_m1p0_lc0p05_step_100000.ckpt
```

Dropout consistency is configured in `config/config_specter_dropout.py` with:

- `MARGIN`
- `LAMBDA_CONSISTENCY`
- `DISTANCE_METRIC`

### SciCSE

Create SciCSE datasets first if they do not exist:

```bash
python utils/create_scicse_dataset.py --input data/train_converted.pkl --output data/train_scicse.pkl
python utils/create_scicse_dataset.py --input data/val_converted.pkl --output data/val_scicse.pkl
```

Then train:

```bash
python train/train_scicse.py
```

Resume:

```bash
python train/train_scicse.py --resume checkpoints/scicse_step_50000.ckpt
```

## Evaluation

### Export embeddings

Export SciDocs embeddings to JSONL:

```bash
python eval/save_embeddings.py --model specter --checkpoint-path checkpoints/results.ckpt --output-file data/embeddings/specter.jsonl
```

Examples:

```bash
python eval/save_embeddings.py --model scibert --output-file data/embeddings/scibert.jsonl
python eval/save_embeddings.py --model scicse --output-file data/embeddings/scicse.jsonl
python eval/save_embeddings.py --model specter2 --output-file data/embeddings/specter2.jsonl
python eval/save_embeddings.py --model scincl --output-file data/embeddings/scincl.jsonl
```

For dropout checkpoints, pass the generated model name and checkpoint path:

```bash
python eval/save_embeddings.py \
  --model specter_dropout_l2_m1p0_lc0p05 \
  --checkpoint-path checkpoints/results_specter_dropout_l2_m1p0_lc0p05.ckpt \
  --output-file data/embeddings/specter_dropout_l2_m1p0_lc0p05.jsonl
```

### MAG/MeSH classification

`eval/classification.py` loads embeddings and trains linear SVM classifiers for MAG and MeSH:

```bash
python eval/classification.py --embeddings-path data/embeddings/specter.jsonl --n-jobs 12
```
