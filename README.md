# BCC-Net: Body-Centred Consistency for Signer-Independent Sign Language Recognition, and What Really Helps

**Ali Magdi Elborki** — King Fahd University of Petroleum and Minerals (KFUPM)
ICS 590-02, Special Topics in Deep Learning, Term 261 (Fall 2026)

Isolated sign language recognition from MediaPipe keypoints, evaluated on signers the model has never seen (leave-one-signer-out). BCC-Net combines body-centred, shoulder-scaled input normalisation, a lightweight 1D-CNN, two-view consistency training and **Body-Swap**, an augmentation that gives the second view another signer's hand bone lengths. Every component is tested against a matched-compute control on two datasets: **KArSL-100** (Arabic, 3 signers) and **LSA64** (Argentinian, 10 signers).

![BCC-Net pipeline](docs/architecture.png)

## Main findings

- Signer-independent accuracy rises from 79.6% with 2 training signers to 88.6% with 4 and 93.9% with 9 (1D-CNN, LSA64): the number of training signers is the largest factor.
- Body-centred normalisation replicates on both datasets and helps most when signers are scarce: +6.4 points for the CNN and +11.8 for the Transformer with 2 training signers (p < 5e-6).
- The 1D-CNN generalises best to unseen signers; the Transformer is best on seen signers.
- Body-Swap adds nothing beyond plain two-view consistency, and consistency itself does not replicate on LSA64.
- A linear signer-identity probe shows that how much identity a model encodes does not predict how well it generalises.

## Repository layout

```
scripts/          keypoint extraction, training (all models and interventions), probe, statistics
results/          every run's log (results.jsonl = KArSL, lsa64.jsonl = LSA64), probes, summaries
figure_scripts/   scripts that produced the report figures and the per-class analysis
docs/             architecture figure
```

## Environment

Python 3, PyTorch 2.x with CUDA. Keypoint extraction uses MediaPipe 0.10.14 in a separate environment.

```bash
pip install -r requirements.txt
```

## Usage

```bash
# 1. Extract keypoints
python scripts/extract_keypoints.py --help      # KArSL frame folders -> .npz
python scripts/extract_video.py --help          # LSA64 videos -> .npz

# 2. Train (full BCC-Net, signer 02 held out)
python scripts/train_baseline.py --mode si --test 02 --model cnn --aug \
    --norm center --flags --bone signer --cons 1 --seed 0

# 3. Identity probe, tables and paired tests
python scripts/probe_signer.py --help
python scripts/summarize_results.py --help
python scripts/compare_runs.py <run_A> <run_B> [results/results.jsonl]
```

Main options of `train_baseline.py`:

| Option | Values |
|---|---|
| `--mode` | `sd` (signer-dependent) or `si` (signer-independent) |
| `--model` | `mlp`, `cnn`, `lstm`, `transformer` |
| `--norm` | `none`, `center`, `center_hand` |
| `--bone` | `none`, `random`, `signer` (Body-Swap) |
| `--cons` | consistency weight λ |
| `--twoview` | two views without the KL term (control) |
| `--n-train-signers` | number of training signers K |
| `--parts` | `all`, `hands`, `face` |

The figure scripts read keypoint metadata from `data/` by default; set `DATA_DIR` to use another folder.

## Datasets and base paper

- KArSL: Sidig et al., *KArSL: Arabic Sign Language Database*, ACM TALLIP 2021.
- LSA64: Ronchetti et al., *LSA64: A Dataset for Argentinian Sign Language*, CACIC 2016.
- Base paper: Alyami, Luqman and Hammoudeh, *Isolated Arabic Sign Language Recognition Using a Transformer-based Model and Landmark Keypoints*, ACM TALLIP 2024.

Datasets are not redistributed here; download them from their official sources.
