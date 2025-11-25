# Face Blending + MIA — R&D Project

Ce dépôt contient:
- REPORT.md (étude d’investigation complète)
- Code de génération d’identités synthétiques (blending k≥2)
- Entraînement CNN (classification)
- Attaques MIA (loss-based, shadow-model)
- Annexes (RGPD, risques, Gantt, BibTeX)
- Package de reproductibilité (conda, Docker)

## Prérequis
- Python 3.11, CUDA (4090 / A100-40GB)
- Conda/Mamba recommandé

## Installation
```bash
# Créer l’environnement
conda env create -f env.yml
conda activate faceblend-mia
```

## Données (sources académiques seulement)
- **Images réelles (base de données originelle)** : sous-ensemble FFHQ/CelebA déjà extraites en PNG dans `data/real_faces/extracted/ffhq_XXXX.png` (ce sont les visages de donneurs réels).
- **Images fictives (identités synthétiques)** : toujours générées dans un dossier de sortie `outputs/synth_*` (voir ci-dessous). Visuellement, tout ce qui vit sous `data/real_faces/` est **réel**, tout ce qui vit sous `outputs/` est **synthétique**.

## Génération du dataset synthétique (blending)
Approche retenue (au lieu des GAN): 68 repères → Delaunay → warp affine → fusion photométrique de k≥2 donneurs (réf. Ghorbel et al., 2024). Deux méthodes de fusion disponibles:
- multiband (par défaut): pyramides Laplaciennes (multi‑échelle) pour réduire les coutures/couleurs
- alpha: moyenne pondérée simple

```bash
python scripts/generate_dataset.py \
  --input_dir data/real_faces \
  --output_dir outputs/synthetic \
  --config configs/experiment.yaml
```
Réglez la méthode dans `configs/experiment.yaml` via `dataset.method` (multiband|alpha), `multiband_levels`, et `color_correction`.

Sortie:
- images blendées par identité: `outputs/synthetic/{train,test}/synthetic_id_*/img_*.png`
- métadonnées: `outputs/synthetic/metadata.jsonl`

## Entraînement du modèle cible (classification)
```bash
python -m src.training.train \
  --data_dir outputs/synthetic \
  --arch resnet18 --epochs 10 --batch_size 64 --lr 1e-3 --amp
```
Sortie:
- modèle: `outputs/models/target_model.pth`
- per-example losses: `outputs/metrics/target_{train,test}_losses.csv`

## MIA — Loss-based
```bash
python -m src.mia.loss_attack \
  --model outputs/models/target_model.pth \
  --data_dir outputs/synthetic \
  --out_dir outputs/mia
```
Sortie: `outputs/mia/loss_based_results.json`

## MIA — Shadow-model (logistic regression sur (top1_conf, loss))
```bash
python -m src.mia.shadow_model \
  --data_dir outputs/synthetic \
  --n_shadows 3 \
  --arch resnet18 \
  --epochs 5 \
  --out_dir outputs/mia
```
Sortie: `outputs/mia/shadow_model_results.json`

## Configuration d’expérience
Éditez `configs/experiment.yaml` (k, poids, tailles, backbones, etc.).

## RGPD & conformité
Voir `docs/annexes/legal_checklist.md`. Aucune donnée ni sortie ne doit être stockée hors UE sans SCC. Utilisation strictement recherche, avec citations des datasets.

## Licence / Citations
Voir `docs/annexes/references.bib` et data-card/model-card templates.
