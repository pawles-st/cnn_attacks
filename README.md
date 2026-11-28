# Group 6 – Adversarial Attacks on CNNs & Defenses

## Setup (Local or Google Colab)
1. In Google Colab, enable GPU: **Runtime -> Change runtime type -> T4 GPU**.
2. Clone the repo and run scripts directly:
   ```bash
   !git clone <YOUR_GITHUB_REPO_URL>
   %cd <YOUR_REPO_NAME>
   ```
3. Do **not** commit `data/` or `checkpoints/*.pth` to Git. Share trained `.pth` files via the team Google Drive folder.

## Team Ownership (Core)
- **Person 1 (Lead):** `dataset_loader.py`, `model.py`, `train_baseline.py`
- **Person 2:** `attack_fgsm.py`
- **Person 3:** `attack_pgd.py`
- **Person 4:** `defense.py`, `generate_visuals.py`

## Quick Usage
```bash
python train_baseline.py --dataset cifar10 --epochs 15
```
