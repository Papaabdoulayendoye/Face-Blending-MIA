# CMD — Cheat Sheet des commandes

Toutes les commandes supposent que vous êtes dans le dossier racine du projet cloné sur le Desktop :

```bash
cd "C:\Users\papaa\Desktop\R&D"
```

Sous **Git Bash** (MINGW64), il faut aussi définir `PYTHONPATH=.` devant les commandes Python pour que le package `src` soit trouvé.

---

## 1. Environnement Python

```bash
# Créer l'environnement
conda env create -f env.yml

#Installer certain package indispensable
# conda install pytorch torchvision cudatoolkit -c pytorch
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia
   
# Activer l'environnement
conda activate faceblend-mia
```

Dépendances clés : PyTorch + torchvision, OpenCV, face-alignment (landmarks), Opacus (DP-SGD), scikit-learn.

---

## 2. Génération des images synthétiques (blending)

### 2.1. Dataset synthétique de base (config par défaut `configs/experiment.yaml`)

```bash
PYTHONPATH=. python scripts/generate_dataset.py \
  --input_dir data/real_faces/extracted \
  --output_dir outputs/synthetic \
  --config configs/experiment.yaml
```

- `PYTHONPATH=.` : indique à Python d’ajouter le dossier courant au chemin de modules (sinon `src` n’est pas trouvé).
- `--input_dir` : dossier contenant les **images réelles** (donneurs) déjà extraites.
- `--output_dir` : dossier où seront écrites les **images fictives** et `metadata.jsonl`.
- `--config` : fichier YAML qui fixe `k`, nombre d’identités, images par identité, méthode de blending, etc.

Rappel humain :
- **Images réelles** (donneurs) : `data/real_faces/extracted/ffhq_XXXX.png`.
- **Images fictives** : `outputs/synthetic/{train,test}/synthetic_id_*/img_*.png`.

### 2.2. Exemples spécifiques k>2

#### k=3, poids uniformes, petit pilote

```bash
PYTHONPATH=. python scripts/generate_dataset.py \
  --input_dir data/real_faces/extracted \
  --output_dir outputs/synth_k3_uniform_pilot \
  --config configs/experiments/k3_uniform_baseline.yaml
```

- Identités : `num_identities` + `images_per_identity` sont lus depuis le YAML (pilote k=3).

#### k=3, Dirichlet, dataset principal

```bash
PYTHONPATH=. python scripts/generate_dataset.py \
  --input_dir data/real_faces/extracted \
  --output_dir outputs/synth_k3_dirichlet \
  --config configs/experiments/k3_dirichlet_dpsgd_eps3.yaml
```

- `weights: "dirichlet"` dans le YAML → tirage multi-donneur plus homogène (réduit la dominance d’un seul visage réel).

#### k=4, poids uniformes, pilote

```bash
PYTHONPATH=. python scripts/generate_dataset.py \
  --input_dir data/real_faces/extracted \
  --output_dir outputs/synth_k4_uniform_pilot \
  --config configs/experiments/k4_uniform_dpsgd_eps3.yaml \
  --num_ids 20 --imgs_per_id 5
```

- `--num_ids` : force le nombre d’identités synthétiques (écrase la valeur du YAML).
- `--imgs_per_id` : force le nombre d’images par identité synthétique (écrase la valeur du YAML).

---

## 3. Entraînement du modèle cible (baseline, sans DP)

### 3.1. Baseline sur dataset synthétique par défaut

```bash
PYTHONPATH=. python -m src.training.train \
  --data_dir outputs/data/synthetic \
  --arch resnet18 \
  --epochs 10 \
  --batch_size 64 \
  --lr 1e-3 \
  --weight_decay 1e-4 \
  --early_stop_patience 3
```

- `--data_dir` : racine du dataset synthétique avec `train/` et `test/` (ici `outputs/data/synthetic`).
- `--arch` : backbone (ici ResNet‑18). `efficientnet_b0` est aussi disponible.
- `--epochs` : nombre de passes sur les données.
- `--batch_size` : taille du mini-batch.
- `--lr` : learning rate (AdamW).
- `--weight_decay` : régularisation L2.
- `--early_stop_patience` : arrête si la loss de validation n’améliore plus pendant N époques (0 = désactivé).

Sorties principales :
- Modèle : `outputs/models/target_model.pth` (baseline).
- Pertes par exemple : `outputs/metrics/baseline/target_{train,test}_losses.csv`.

### 3.2. Baseline sur un dataset k=3 spécifique (ex. Dirichlet)

```bash
PYTHONPATH=. python -m src.training.train \
  --data_dir outputs/data/synth_k3_dirichlet \
  --arch resnet18 \
  --epochs 10 \
  --batch_size 64 \
  --lr 1e-3 \
  --weight_decay 1e-4 \
  --early_stop_patience 3
```

Même signification que ci‑dessus, mais sur le dataset k=3 Dirichlet (`outputs/data/synth_k3_dirichlet`).

---

## 4. Entraînement avec DP-SGD (Opacus)

### 4.1. DP-SGD sur k=3 Dirichlet (config « forte » ≈ ε=1.54)

```bash
PYTHONPATH=. python -m src.training.train_dp \
  --data_dir outputs/synth_k3_dirichlet \
  --arch dp_cnn \
  --epochs 15 \
  --batch_size 32 \
  --lr 8e-3 \
  --epsilon 2.0 \
  --delta 1e-5 \
  --max_grad_norm 1.0 \
  --early_stop_patience 5
```

- `--arch dp_cnn` : petit CNN sans BatchNorm ni résidus, compatible DP‑SGD.
- `--epsilon` / `--delta` : budget de confidentialité visé (Opacus ajuste le bruit pour approcher ε cible).
- `--max_grad_norm` : norme max des gradients (clipping par‑exemple).
- `--early_stop_patience` : early stopping sur la loss de validation.

Les pertes sont exportées dans `outputs/metrics/dp_eps2/target_{train,test}_losses.csv`.

Sorties principales :
- Modèle DP : `outputs/models/target_model_dp_eps2.pth`
- Pertes par exemple (DP) :
  - `outputs/metrics/dp_eps2/target_train_losses.csv`
  - `outputs/metrics/dp_eps2/target_test_losses.csv`

### 4.2. Autre exemple DP-SGD (ε≈3) sur un pilote k=3

```bash
PYTHONPATH=. python -m src.training.train_dp \
  --data_dir outputs/synth_k3_uniform_pilot \
  --arch dp_cnn \
  --epochs 5 \
  --batch_size 64 \
  --lr 5e-3 \
  --epsilon 3.0 \
  --delta 1e-5 \
  --max_grad_norm 1.0 \
  --early_stop_patience 2
```

---

## 5. Attaques MIA

### 5.1. Loss-based MIA (Yeom et al.) sur modèle baseline

Sur le modèle entraîné avec `src.training.train` (fichiers `outputs/metrics/baseline/target_*.csv`) :

```bash
PYTHONPATH=. python -m src.mia.loss_attack \
  --data_dir outputs/data/synthetic \
  --metrics_csv_dir outputs/metrics/baseline \
  --out_dir outputs/mia/baseline \
  --balanced
```

- `--metrics_csv_dir` : dossier contenant `target_train_losses.csv` et `target_test_losses.csv` (baseline).
- `--out_dir` : dossier de sortie sous `outputs/mia/` (ici `baseline`).
- `--balanced` : en plus des métriques globales, calcule les métriques sur un subset équilibré (même nb de membres / non‑membres).

Sortie : `outputs/mia_baseline/loss_based_results.json`.

### 5.2. Loss-based MIA sur modèle DP-SGD k=3 Dirichlet (config gagnante)

```bash
PYTHONPATH=. python -m src.mia.loss_attack \
  --data_dir outputs/data/synth_k3_dirichlet \
  --metrics_csv_dir outputs/metrics/dp_eps2 \
  --out_dir outputs/mia/k3_dirichlet_dp_eps2 \
  --balanced
```

- La métrique clé pour l’objectif est `balanced_precision` (≈ 0.50 ≤ 0.55).

### 5.3. Shadow-model MIA (Shokri et al.)

Sur un dataset synthétique quelconque (ex. `outputs/data/synthetic`) :

```bash
PYTHONPATH=. python -m src.mia.shadow_model \
  --data_dir outputs/data/synthetic \
  --n_shadows 3 \
  --arch resnet18 \
  --epochs 5 \
  --out_dir outputs/mia/shadow_baseline
```

- `--n_shadows` : nombre de modèles shadow entraînés.
- `--arch` / `--epochs` : backbone et durée d’entraînement des shadows.

Sortie : `outputs/mia_shadow/shadow_model_results.json`.

---

## 6. Tests rapides

### 6.1. Tests unitaires de base (warp/triangles)

```bash
PYTHONPATH=. pytest tests/test_utils.py
```

Ou sans pytest installé :

```bash
PYTHONPATH=. python -m pytest tests/test_utils.py
```

---

## 7. Commandes « tout-en-un » (pipeline minimal)

### 7.1. Pipeline baseline simple

```bash
# (Dans Git Bash avec le venv déjà activé)
cd "C:\Users\papaa\Desktop\R&D"

# 1) Générer des identités synthétiques de base
PYTHONPATH=. python scripts/generate_dataset.py \
  --input_dir data/real_faces/extracted \
  --output_dir outputs/data/synthetic \
  --config configs/experiment.yaml

# 2) Entraîner le modèle cible baseline
PYTHONPATH=. python -m src.training.train \
  --data_dir outputs/data/synthetic \
  --arch resnet18 --epochs 10 --batch_size 64 --lr 1e-3 --weight_decay 1e-4 --early_stop_patience 3

# 3) Lancer l’attaque MIA loss-based
PYTHONPATH=. python -m src.mia.loss_attack \
  --data_dir outputs/data/synthetic \
  --metrics_csv_dir outputs/metrics/baseline \
  --out_dir outputs/mia/baseline \
  --balanced
```

### 7.2. Pipeline k=3 Dirichlet + DP-SGD (config objectif ≤55%)

```bash
# (Dans Git Bash avec le venv déjà activé)
cd "C:\Users\papaa\Desktop\R&D"

# 1) Générer dataset k=3 Dirichlet
PYTHONPATH=. python scripts/generate_dataset.py \
  --input_dir data/real_faces/extracted \
  --output_dir outputs/data/synth_k3_dirichlet \
  --config configs/experiments/k3_dirichlet_dpsgd_eps3.yaml

# 2) Entraîner modèle DP-SGD (dp_cnn, epsilon≈1.54)
PYTHONPATH=. python -m src.training.train_dp \
  --data_dir outputs/data/synth_k3_dirichlet \
  --arch dp_cnn \
  --epochs 15 \
  --batch_size 32 \
  --lr 8e-3 \
  --epsilon 2.0 \
  --delta 1e-5 \
  --max_grad_norm 1.0 \
  --early_stop_patience 5

# 3) Lancer MIA loss-based avec métriques balanced
PYTHONPATH=. python -m src.mia.loss_attack \
  --data_dir outputs/data/synth_k3_dirichlet \
  --metrics_csv_dir outputs/metrics/dp_eps2 \
  --out_dir outputs/mia/k3_dirichlet_dp_eps2 \
  --balanced
```
