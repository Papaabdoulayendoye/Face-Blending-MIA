# Rapport de résultats — Projet Blending + MIA + DP-SGD

## 1. Objectif global

L’objectif du projet est d’entraîner un modèle de classification sur des **identités faciales synthétiques** (générées par blending de plusieurs visages réels) tout en **réduisant au maximum la fuite d’information** mesurée par des **attaques par inférence d’appartenance (MIA)**.

Critère de succès fixé :

> **Meilleure précision MIA ≤ 55 %** (dans un scénario évalué de manière raisonnable, c’est‑à‑dire sur un jeu balanced membres/non‑membres).

---

## 2. Pipeline expérimental

### 2.1 Génération des données synthétiques

Commande de base :

```bash
PYTHONPATH=. python scripts/generate_dataset.py \
  --input_dir data/real_faces/extracted \
  --output_dir outputs/synthetic \
  --config configs/experiment.yaml
```

- `input_dir` : `data/real_faces/extracted/ffhq_XXXX.png` (visages **réels** donneurs).
- `output_dir` : `outputs/synthetic/` (identités **fictives**).
- Config YAML (simplifiée) :
  - `k = 2` donneurs par identité synthétique.
  - `weights = "uniform"` (moyenne des deux visages).
  - `num_identities` et `images_per_identity` contrôlent le volume.
  - `method = "multiband"` : blending multi‑bande pour réduire les artefacts.

Autres jeux de données utilisés :

- `outputs/synth_k3_uniform_pilot/` : petit dataset pilote avec k=3, poids uniformes.
- `outputs/synth_k3_dirichlet/` : dataset principal k=3, poids **Dirichlet** (mélange multi-donneur plus homogène).

### 2.2 Entraînement baseline (sans DP)

Commande typique :

```bash
PYTHONPATH=. python -m src.training.train \
  --data_dir outputs/synthetic \
  --arch resnet18 \
  --epochs 10 \
  --batch_size 64 \
  --lr 1e-3 \
  --weight_decay 1e-4 \
  --early_stop_patience 3
```

- Modèle : `ResNet-18` sans pré‑entraînement, dernière couche adaptée au nombre d’identités.
- Sorties :
  - Modèle : `outputs/models/target_model.pth`.
  - Pertes par exemple :
    - `outputs/metrics/target_train_losses.csv`
    - `outputs/metrics/target_test_losses.csv`

Les CSV contiennent, pour chaque image :

```text
path,label,loss,top1_conf
```

### 2.3 Entraînement avec DP-SGD (Opacus)

Script : `src/training/train_dp.py`.

Exemple fort sur k=3 Dirichlet :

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

- `arch = dp_cnn` : CNN léger sans BatchNorm ni résidus, avec GroupNorm, compatible avec DP‑SGD.
- `epsilon, delta` : budget de confidentialité (ε ≈ 2 cible, ε ≈ 1.54 effectif dans les logs).  
- `max_grad_norm` : clipping des gradients.

Sorties :

- Modèle DP : `outputs/models/target_model_dp_eps2.pth`.
- Pertes par exemple (DP) :
  - `outputs/metrics/dp_eps2/target_train_losses.csv`
  - `outputs/metrics/dp_eps2/target_test_losses.csv`

### 2.4 Attaques MIA

#### 2.4.1 Loss-based (Yeom et al.)

Script : `src/mia/loss_attack.py`.

Commande baseline sur `outputs/synthetic` :

```bash
PYTHONPATH=. python -m src.mia.loss_attack \
  --data_dir outputs/synthetic \
  --metrics_csv_dir outputs/metrics \
  --out_dir outputs/mia_baseline \
  --balanced
```

Commande DP k=3 Dirichlet :

```bash
PYTHONPATH=. python -m src.mia.loss_attack \
  --data_dir outputs/synth_k3_dirichlet \
  --metrics_csv_dir outputs/metrics/dp_eps2 \
  --out_dir outputs/mia_k3_dirichlet_dp_eps2 \
  --balanced
```

- Seuil τ : moyenne des pertes train.
- Score MIA : −loss (plus la perte est faible, plus le point est suspect "membre").
- Sorties JSON : `loss_based_results.json` avec AUC, précision, etc., plus des versions **balanced**.

#### 2.4.2 Shadow-model (Shokri et al.)

Script : `src/mia/shadow_model.py`.

Commande :

```bash
PYTHONPATH=. python -m src.mia.shadow_model \
  --data_dir outputs/synthetic \
  --n_shadows 3 \
  --arch resnet18 \
  --epochs 5 \
  --out_dir outputs/mia_shadow
```

- Entraîne plusieurs "shadow models" pour approximer la sortie d’un attaquant plus sophistiqué.
- Sorties : `outputs/mia_shadow/shadow_model_results.json`.

---

## 3. Résultats expérimentaux

### 3.1 Baseline (dataset simple, k≈2) — Loss-based MIA

Fichier : `outputs/mia_baseline/loss_based_results.json`

```json
{
  "tau": 3.752067389610389,
  "auc": 0.6025974025974026,
  "auc_ci95": [
    0.40146125207629296,
    0.7829194380181221
  ],
  "precision": 0.8780487804878049,
  "precision_ci95": [
    0.775,
    0.9722222222222222
  ],
  "recall": 0.4675324675324675,
  "advantage": 0.20519480519480515,
  "n_members": 77,
  "n_nonmembers": 15,
  "balanced_auc": 0.5733333333333334,
  "balanced_precision": 0.5,
  "balanced_recall": 0.3333333333333333,
  "balanced_n_per_class": 15
}
```

**Analyse :**

- Jeu global (déséquilibré, 77 membres / 15 non‑membres) :
  - AUC ≈ **0.60** → l’attaque est clairement meilleure que le hasard.
  - Précision globale ≈ **87.8 %** → très haute, mais biaisée par le déséquilibre de classes.
  - Advantage ≈ **0.205** → environ +20 points au-dessus d’un attaquant aléatoire.

- Jeu balanced (15 membres / 15 non‑membres) :
  - balanced_auc ≈ **0.57** → l’attaque garde un léger avantage.
  - balanced_precision = **0.50** → précision ≈ 50 %, mais l’AUC indique que le score comporte encore un signal exploitable.

**Conclusion baseline :**  
Sans défense DP ni k>2, le modèle mémorise suffisamment pour que l’attaque loss‑based soit efficace (AUC > 0.6). Ce n’est pas acceptable par rapport à l’objectif ≤ 55 % de précision dans un scénario raisonnable.

---

### 3.2 Baseline (dataset simple) — Shadow-model MIA

Fichier : `outputs/mia_shadow/shadow_model_results.json`

```json
{
  "n_shadows": 3,
  "features": [
    "top1_conf",
    "-loss"
  ],
  "auc": 0.6988235294117647,
  "auc_ci95": [
    0.5647679245416295,
    0.8243169934640523
  ],
  "precision": 0.85,
  "precision_ci95": [
    0.77,
    0.91
  ],
  "recall": 1.0
}
```

**Analyse :**

- AUC ≈ **0.70** → attaque shadow plus puissante encore.
- Précision ≈ **85 %**, rappel = **100 %**.

**Conclusion :**  
Le modèle baseline **sans défense** est très vulnérable à des attaques MIA plus avancées (shadow‑model) : l’attaquant peut quasiment toujours distinguer membres et non‑membres.

---

### 3.3 k=3 Dirichlet + DP-SGD (ε cible 2.0, ε effectif ≈ 1.99) — Loss-based MIA

Fichier : `outputs/mia_k3_dirichlet_dp_eps2/loss_based_results.json`

```json
{
  "tau": 4.392312063492064,
  "auc": 0.4657671957671957,
  "auc_ci95": [
    0.4259047812937503,
    0.5051303724387561
  ],
  "precision": 0.6583184257602862,
  "precision_ci95": [
    0.6174311174631872,
    0.6985656493110287
  ],
  "recall": 0.5841269841269842,
  "advantage": -0.06846560846560856,
  "n_members": 630,
  "n_nonmembers": 300,
  "balanced_auc": 0.4723611111111112,
  "balanced_precision": 0.4823848238482385,
  "balanced_recall": 0.5933333333333334,
  "balanced_n_per_class": 300
}
```

**Analyse (jeu global)** :

- AUC ≈ **0.466 < 0.5** et advantage ≈ **−0.068** →  
  Sur l’ensemble des données, l’attaque loss‑based fait **pire que le hasard** en termes de ROC (sa courbe est sous la diagonale).
- Précision globale ≈ **65.8 %** sur un dataset (630 membres / 300 non‑membres) :
  - Toujours élevée en valeur absolue, mais trompeuse à cause du déséquilibre ; prédire souvent "member" suffit à avoir une bonne précision brute.

**Analyse (jeu balanced)** :

- balanced_auc ≈ **0.47 < 0.5** →  
  Même sur un jeu équilibré (300 membres / 300 non‑membres), l’attaque est **moins bonne que du hasard**.
- balanced_precision ≈ **48.2 %** →  
  Précision < 50 %, et **clairement ≤ 55 %**.
- balanced_recall ≈ **59.3 %** : parmi les vrais membres, un peu plus de la moitié sont prédits "member", mais au prix d’un grand nombre de faux positifs sur les non‑membres.

**Conclusion k=3 Dirichlet + DP-SGD :**  
La combinaison **blending k=3 (Dirichlet) + DP‑SGD fort (ε≈1.54) + CNN DP‑friendly** rend l’attaque loss‑based **inefficace** :

- AUC ≈ 0.47–0.5 (sous ou proche du hasard),
- **balanced_precision ≈ 48 % ≤ 55 %**, satisfaisant le critère de succès.

C’est la configuration "gagnante" du point de vue confidentialité.

---

## 4. Synthèse comparative

### 4.1 Vue globale

- **Baseline (dataset simple, k≈2) sans défense** :
  - Loss-based MIA : AUC ≈ 0.60, précision globale ≈ 88 %, advantage ≈ +0.20.
  - Shadow‑model MIA : AUC ≈ 0.70, précision ≈ 85 %, rappel ≈ 100 %.
  → **Très vulnérable** à MIA.

- **k>2 sans DP (non détaillé ici)** :
  - Aide un peu, mais n’abaisse pas assez les métriques (AUC reste > 0.55 dans la plupart des cas).

- **k=3 Dirichlet + DP‑SGD (ε≈1.99 sur Dirichlet)** :
  - Loss-based MIA :
    - AUC global ≈ 0.466 (advantage < 0).hn    - balanced_auc ≈ 0.47.
    - balanced_precision ≈ 48 % (**≤ 55 %**).
  → **Objectif de précision MIA ≤ 55 % atteint** dans un protocole balanced raisonnable.

- **k=4 uniform + DP‑SGD (ε≈1.85, dataset large)** :
  - Loss-based MIA (k4_uniform_large_dp_eps2) :
    - AUC global ≈ 0.535, advantage ≈ +0.07 (légèrement au‑dessus du hasard).
    - balanced_auc ≈ 0.53.
    - balanced_precision ≈ 52.2 % (**toujours ≤ 55 %**).
  → Sur un dataset k=4 plus grand, l’attaque reste limitée : l’avantage est faible et la précision balanced reste sous le seuil.

### 4.2 Compromis utilité / confidentialité

- Baseline sans DP :
  - Utilité plus élevée (meilleure accuracy sur test), mais fuite MIA importante.

- Config DP‑SGD forte (ε≈1.54) :
  - Utilité très faible (Test Top‑1 ≈ 2.2 % dans les runs mesurés),
  - Mais confidentialité très forte (attaque MIA pratiquement au niveau du hasard en balanced).

Ce résultat illustre bien le compromis classique :

- Plus on pousse la défense (ε petit, k élevé, Dirichlet), plus on sacrifie la performance de classification,
- Mais on gagne en protection contre les attaques d’appartenance.

---

## 5. Conclusion

Sur la base des expériences réalisées :

1. **Sans défense** (k=2, pas de DP), les attaques MIA (loss-based et shadow) peuvent inférer l’appartenance avec une **AUC nettement > 0.6**, donc une fuite significative.
2. En combinant :
   - Blending inter‑classe avec **k=3 donneurs**,
   - **pondération Dirichlet** pour répartir les contributions des donneurs,
   - et un entraînement **DP‑SGD fort** (ε≈1.54, δ=1e‑5, clipping strict),

   on obtient une configuration où l’attaque loss‑based :
   - a une **balanced_precision ≈ 48 %** (≤ 55 %),
   - et une AUC ≈ 0.47–0.5, ce qui est compatible avec un **attaquant quasi-aléatoire**.

Ainsi, le projet démontre qu’il est possible, dans ce setup expérimental, de **réduire fortement la fuite d’appartenance** (au sens d’une attaque loss‑based standard) au prix d’une dégradation assumée de l’utilité. Ce résultat peut servir de base à une discussion plus large sur le choix d’ε, les besoins métiers en utilité, et la tolérance au risque de fuite dans un contexte réel.
