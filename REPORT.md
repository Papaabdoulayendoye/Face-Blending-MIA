# Étude d’investigation — Synthèse d’identités faciales fictives par blending inter-classe et évaluation de la confidentialité via MIA

## 1. Résumé exécutif (≤ 200 mots)
Nous étudions un pipeline visant à: (i) générer à grande échelle des visages fictifs par blending inter-classe (k ≥ 2 donneurs réels par identité synthétique), (ii) entraîner un CNN de classification sur ces identités artificielles, et (iii) quantifier la mémorisation résiduelle via des attaques par inférence d’appartenance (MIA). Le blending s’appuie sur l’alignement par repères (68 points), triangulation de Delaunay, warping affine et fusion photométrique corrigée (couleur/illumination). Nous comparerons des backbones compacts (ResNet-18, EfficientNet-B0) et des mécanismes de défense (régularisation, DP-SGD). Les MIA incluent au minimum shadow-model (Shokri et al., 2017) et loss-based (Yeom et al., 2018; Salem et al., 2019). Les métriques de confidentialité couvrent ε/δ (si DP), AUC ROC, précision, avantage (2×(AUC–0,5)), et precision@k. Contraintes: seules des sources académiques ouvertes (CelebA, FFHQ) avec citation; pas de stockage cloud hors UE; exécution sur une RTX 4090 ou A100‑40 GB; budget ≤ 500 GPU‑h. Critère de succès: meilleure précision MIA ≤ 55%. Le livrable inclut un protocole expérimental testable, un registre des risques, un package de reproductibilité (conda, Docker, data/model cards), et un Gantt 12 semaines (2 ETP, buffer). L’objectif est de démontrer qu’un dataset d’identités synthétiques réduit la fuite d’appartenance sans sacrifier fortement l’utilité.

## 2. État de l’art (avec DOI / arXiv)

### 2.1 Blending & morphing facial au-delà de la simple augmentation
- Blending inter‑classe basé repères/triangles: Ghorbel et al., 2024 (ICPRAM) — pipeline landmarks + Delaunay + fusion, pour créer de nouvelles identités (au‑delà de l’augmentation intra‑classe). DOI: https://doi.org/10.5220/0012357900003654  
- Alignement facial 68 points: Kazemi & Sullivan, 2014 (CVPR) — régression d’arbres rapide pour l’alignement. DOI: https://doi.org/10.1109/CVPR.2014.241  
- Poisson image blending (correction photométrique): Pérez et al., 2003. DOI: https://doi.org/10.1145/882262.882269  
- Morphing et vulnérabilité FR: Ferrara et al., 2014 (“Magic Passport”, ICB) — montre que des morphs peuvent tromper les systèmes FR. DOI: https://doi.org/10.1109/ICB.2014.6914129  
- Mesure de changement d’identité: ArcFace embeddings (Deng et al., 2019). DOI: https://doi.org/10.1109/CVPR.2019.00482  arXiv: https://arxiv.org/abs/1801.07698

Points clés: (i) multi‑source blending (k≥2) pour « casser » l’identité des donneurs, (ii) contrôle des artefacts (SSIM, symétrie, cohérence couleur), (iii) vérification d’identité via distance angulaire ArcFace.

### 2.2 Attaques par inférence d’appartenance (shadow-model, score-based, loss-based)
- Shadow‑model (Shokri et al., 2017, IEEE S&P) — attaque fondatrice, apprend un classificateur membre/non‑membre via modèles « ombre ». DOI: https://doi.org/10.1109/SP.2017.41  arXiv: https://arxiv.org/abs/1610.05820  
- Loss‑based (Yeom et al., 2018, IEEE CSF) — décision à partir de la perte par‑exemple; seuil fondé sur la généralisation. DOI: https://doi.org/10.1109/CSF.2018.00027  arXiv: https://arxiv.org/abs/1709.01604  
- Score‑based sans shadow (Salem et al., 2019, “ML‑Leaks”) — exploite logits/probas pour décider l’appartenance. arXiv: https://arxiv.org/abs/1806.01246  
- Analyse unifiée et bornes: Carlini et al., 2022 (“From First Principles”, USENIX). arXiv: https://arxiv.org/abs/2112.03570  
- White‑box avancée: Nasr et al., 2019 (IEEE S&P). DOI: https://doi.org/10.1109/SP.2019.00065  arXiv: https://arxiv.org/abs/1812.00910

### 2.3 Métriques de confidentialité (ε‑DP, δ‑advantage, ROC‑AUC, precision@k)
- DP‑SGD (Abadi et al., 2016, CCS) + comptabilité “moments accountant”. DOI: https://doi.org/10.1145/2976749.2978318  arXiv: https://arxiv.org/abs/1607.00133  
- Rényi DP (Mironov, 2017) pour composition et suivi d’ε. DOI: https://doi.org/10.1109/CSF.2017.11  arXiv: https://arxiv.org/abs/1702.07476  
- Métriques pratiques: ROC‑AUC, précision, rappel, advantage = 2×(AUC−0,5), precision@k pour risque opérationnel.

## 3. Exigences fonctionnelles (MoSCoW)
- Must (M)
  - M1: Générer des identités synthétiques par blending de k≥2 visages (poids configurables, k variable), avec métadonnées tracées (donneurs, poids, repères, seed).
  - M2: Dataset builder scripté produisant un index JSON/Parquet et un schéma reproductible.
  - M3: Entraîner un CNN (≥ ResNet‑18; batch‑norm, mix‑precision) sur les identités synthétiques.
  - M4: Implémenter deux MIA: shadow‑model et loss‑based; rapporter précision, rappel, ROC‑AUC, advantage, precision@k.
  - M5: Sources exclusives: CelebA, FFHQ; citations/licences intégrées aux data‑cards.
- Should (S)
  - S1: Baseline défense DP‑SGD (ε configurable) via Opacus/TF‑Privacy; suivi ε,δ.
  - S2: Outils de visualisation (courbes ROC, leakage vs. k, confusion).
  - S3: CLI + YAML d’expériences; logs MLflow/CSV.
- Could (C)
  - C1: Raffinement GAN/Restoration (facultatif) pour photoréalisme.
  - C2: Autres MIA (entropy/metric‑based, label‑only) pour comparaison.
- Won’t (W)
  - W1: Pas de stockage cloud hors UE; pas de transfert sans SCC.
  - W2: Pas de collecte PII au‑delà de CelebA/FFHQ autorisés.

## 4. Exigences non fonctionnelles
- Sécurité (Art. 32 RGPD): contrôle d’accès, chiffrement au repos (AES‑XTS), journalisation, CI avec scans dépendances.
- RGPD: base légale “recherche” (Art. 9‑2‑j), minimisation (Art. 5), DPIA si nécessaire, résidence des données UE uniquement.
- Reproductibilité: seeds fixés, env conda + Docker, scripts idempotents, datacards/model‑cards, CI tests unitaires.
- Budget & perf: ≤ 500 GPU‑h cumulés; exécution sur une seule RTX 4090 (24 GB) ou A100‑40 GB; mémoire ≤ 24–40 GB (AMP, accumulation gradients).
- Traçabilité: métadonnées complètes, versionnage (Git, DVC optionnel on‑prem UE).

## 5. Hypothèses & plan expérimental
- Variables indépendantes (IV)
  - IV1: k ∈ {2,3,4}
  - IV2: distribution des poids (uniforme vs. dominant 0,7/0,3 vs. Dirichlet)
  - IV3: backbone ∈ {ResNet‑18, EfficientNet‑B0}
  - IV4: défense ∈ {aucune, L2+dropout, DP‑SGD (ε∈{3,6})}
- Variables dépendantes (DV)
  - DV1: Top‑1 / F1‑macro sur identités synthétiques
  - DV2: MIA (précision, ROC‑AUC, advantage, precision@k)
  - DV3: Distance d’identité aux donneurs (cosine ArcFace)
- Contrôles
  - Splits fixes, mêmes seeds; même budget d’époques/early‑stopping; taille image 224²; mêmes augmentations légères.
- Taille d’échantillon et budget
  - ~120k images synthétiques (p.ex. 6k identités × 20 images) par cellule majeure; échantillons MIA: ≥ 10k membres/10k non‑membres.
  - Puissance: pour détecter une précision MIA de 55% vs 50% au seuil 5%, n=20k requêtes donne puissance > 0,9 (approx. normal).
- Tests statistiques
  - H0: précision MIA = 50%; test unilatéral (binomial exact ou t‑test sur seeds), IC bootstrap (1k rééchantillonnages).
  - ANOVA/Kruskal‑Wallis sur IV→DV; correction FDR si multiples comparaisons.
- Hypothèses
  - H1: Le blending inter‑classe réduit la précision MIA d’au moins 10 points vs. modèle entraîné sur réels non‑mélangés.
  - H2: max cos(ArcFace(synth), ArcFace(donneurs)) < 0,45 pour ≥ 95% des cas.
  - H3: La fuite décroit quand k↑ et que les poids sont plus uniformes.
  - H4: Loss‑based ≈ shadow‑model en AUC (±0,02) pour <5% du coût calcul.

## 6. Justification du langage & framework
- Langage
  - Python: écosystème ML/CV dominant, outillage privacy (Opacus/TF‑Privacy), prototypage rapide, reproductible (conda/Docker).
  - Julia: prometteur mais librairies CV/privacy moins matures. C++: performant mais coûteux en R&D.
- Frameworks
  - PyTorch (recommandé) vs TF: PyTorch plus flexible pour pertes par‑exemple, hooks, AMP; TF‑Privacy possible mais flux de recherche moins agile.
  - OpenCV pour I/O, warps, couleur; Dlib/face_alignment ou MediaPipe pour repères. ArcFace pré‑entraîné pour métriques.

## 7. Schéma d’architecture du pipeline (Mermaid)
```mermaid
flowchart TD
  A[Sources UE: CelebA / FFHQ] --> B[Prétraitement: détection, alignement 68 pts, crop 224]
  B --> C[Sélection k donneurs + poids]
  C --> D[Triangulation de Delaunay]
  D --> E[Warp affine par triangle]
  E --> F[Blending + correction couleur/illumination]
  F --> G[Dataset synthétique + métadonnées]
  G --> H[Entraînement CNN (AMP, early stop)]
  H --> I[Éval. utilité (Top-1, F1)]
  H --> J[MIA: shadow-model & loss-based]
  J --> K[Scores confidentialité: AUC, précision, advantage, ε/δ si DP]
  K --> L[Visualisation & reporting]
  L --> M[Pack reproductibilité (env, Docker, cards)]
```

## 8. Registre des risques (probabilité × impact)
| ID | Risque | Prob. | Impact | Mitigation |
|---|---|---|---|---|
| R1 | Restriction licence/droit d’usage datasets | M | H | Revue légale initiale, citations, usage recherche uniquement, DPIA |
| R2 | MIA > 55% (échec confidentialité) | M | H | Ajuster k/poids, régularisation, early‑stopping, DP‑SGD, transparence des résultats |
| R3 | Défaillances repères/blending (artefacts) | M | M | Filtrage qualité (SSIM, symétrie), re‑essais, seuils δ landmarks |
| R4 | Dépassement budget GPU | M | M | Backbones compacts, AMP, accumulation, moins d’époques, mutualiser ombres |
| R5 | Fuites de données hors UE | L | H | Stockage on‑prem/EU‑cloud only, DLP, audit transferts, SCC si nécessaire |
| R6 | Non‑reproductibilité | M | M | Env verrouillé, CI, seeds, DVC on‑prem, scripts idempotents |
| R7 | Biais démographiques | M | M | Échantillonnage stratifié, audits fairness descriptifs |
| R8 | Faiblesse métriques | L | M | Multiples métriques (AUC, advantage, precision@k), IC bootstrap |

## 9. Checklist éthique & juridique (RGPD art. 5, 9, 32; ISO 31700)
- [ ] Art. 5: minimisation, limitation des finalités, exactitude, conservation limitée, intégrité/confidentialité documentées.  
- [ ] Art. 9: base légale “recherche” (9‑2‑j) + garanties (pseudonymisation, contrôle d’accès).  
- [ ] Art. 32: mesures techniques & organisationnelles (chiffrement, journalisation, revue accès).  
- [ ] Résidence UE: pas de cloud hors UE; transferts soumis à SCC si inévitables.  
- [ ] DPIA: évaluer risques biométriques; registres de traitement.  
- [ ] ISO 31700: principes PbD; notice de confidentialité, contrôle utilisateur quand applicable.  
- [ ] Transparence scientifique: publier protocole, limites, cartes de données/modèles.  

## 10. Backlog projet (template GitHub issues)
```yaml
name: Research Task
description: Template pour une tâche R&D (blending/MIA/évaluation)
title: "[TASK] Titre concis"
labels: ["research", "priority-medium"]
assignees: []
body:
  - type: textarea
    id: background
    attributes:
      label: Contexte
      description: Lien vers protocole/section du repo
    validations:
      required: true
  - type: checkboxes
    id: acceptance
    attributes:
      label: Critères d'acceptation
      options:
        - label: Script génère N images synthétiques + métadonnées validées
        - label: Tests unitaires blending (>95% fidélité warp) passent
        - label: MIA (shadow + loss) produit AUC/precision avec IC bootstrap
  - type: textarea
    id: steps
    attributes:
      label: Étapes
      value: |
        1) Extraction repères (Dlib/face_alignment)
        2) Triangulation + warp
        3) Blending + correction photométrique
        4) Sauvegarde + index metadata
  - type: input
    id: effort
    attributes:
      label: Effort estimé (jours)
      placeholder: "3"
```

## 11. Package de reproductibilité

### 11.1 Conda env
```yaml
name: faceblend-mia
channels: [pytorch, conda-forge]
dependencies:
  - python=3.11
  - pytorch=2.2
  - torchvision
  - cudatoolkit=11.8
  - opencv
  - dlib
  - pip
  - numpy
  - scikit-learn
  - matplotlib
  - pandas
  - pyyaml
  - pillow
  - tqdm
  - jupyterlab
  - pip:
      - face-alignment
      - opacus
      - mlflow
```

### 11.2 Dockerfile (exécutable sur 4090 / A100‑40GB)
```dockerfile
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y python3-pip git && rm -rf /var/lib/apt/lists/*
RUN pip3 install --upgrade pip
RUN pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu118
RUN pip3 install opencv-python-headless dlib face-alignment opacus scikit-learn matplotlib pandas pyyaml pillow tqdm mlflow
WORKDIR /workspace
COPY . /workspace
CMD ["bash"]
```

### 11.3 Data‑card (template)
```yaml
dataset_name: "CelebA / FFHQ (sous-ensemble)"
provenance: "Open academic; usage recherche"
license_and_citation:
  celeba: "Liu et al., ICCV 2015 (cite + URL)"
  ffhq: "Karras et al., 2019 (cite + URL)"
processing:
  alignment: "68-pts (Dlib/face_alignment)"
  blending: "Delaunay + warp affine + correction couleur"
privacy:
  risks: ["Identifiabilité biométrique"]
  mitigations: ["UE-only storage", "pas de diffusion bruts", "identités synthétiques"]
usage_restrictions: ["Recherche uniquement", "Pas de re-identification"]
```

### 11.4 Model‑card (template)
```yaml
model_name: "ResNet-18 (synthetic IDs)"
training_data: "Identités blendées k≥2 (CelebA/FFHQ donneurs)"
metrics:
  utility: {top1: null, f1_macro: null}
  privacy: {mia_precision: null, auc: null, advantage: null, epsilon: null, delta: null}
limitations: ["Fuite d'appartenance possible", "Biais dataset"]
intended_use: ["Recherche", "Évaluation confidentialité"]
```

## 12. Diagramme de Gantt (12 semaines, 2 ETP, avec buffer)
```mermaid
gantt
  title Plan 12 semaines (2 ETP) — inclut 15% buffer
  dateFormat  YYYY-MM-DD
  excludes    weekends

  section Phase 0 — Setup (S1)
  Légal & datasets (revue RGPD, DPIA)      :done,    a1, 2026-01-05, 5d
  Repo, CI, env (conda/Docker)             :active,  a2, after a1, 4d

  section Phase 1 — Blending (S2-S3)
  Implémentation blending k≥2               :b1, 2026-01-15, 9d
  Génération pilote (20k img)               :b2, after b1, 6d
  Contrôles qualité + métriques             :b3, after b2, 4d

  section Phase 2 — Entraînement & Éval (S4-S6)
  Entraînement baselines (R18/Eff-B0)       :c1, 2026-02-05, 9d
  Évaluation utilité + tuning               :c2, after c1, 5d

  section Phase 3 — MIA & Défenses (S7-S9)
  Shadow-model MIA                          :d1, 2026-02-24, 7d
  Loss-based MIA + calibration              :d2, after d1, 4d
  Défense DP-SGD + suivi ε/δ                :d3, after d2, 7d

  section Phase 4 — Analyses & Repro (S10-S12)
  ABL: k, poids, backbones                  :e1, 2026-03-17, 5d
  Pack reproductibilité (cards, scripts)    :e2, after e1, 4d
  Rapport final + buffer                    :e3, after e2, 5d
```

## 13. Références (BibTeX)
```bibtex
@inproceedings{ghorbel2024faceblend,
  author = {Ghorbel, Emna and Maddouri, Ghada and Ghorbel, Faouzi},
  title = {Face Blending Data Augmentation for Enhancing Deep Classification},
  booktitle = {ICPRAM},
  year = {2024},
  pages = {274--280},
  doi = {10.5220/0012357900003654}
}

@inproceedings{kazemi2014one,
  title = {One Millisecond Face Alignment with an Ensemble of Regression Trees},
  author = {Kazemi, Vahid and Sullivan, Josephine},
  booktitle = {CVPR},
  year = {2014},
  doi = {10.1109/CVPR.2014.241}
}

@article{perez2003poisson,
  title = {Poisson Image Editing},
  author = {P{\'e}rez, Patrick and Gangnet, Michel and Blake, Andrew},
  journal = {ACM Trans. Graph.},
  year = {2003},
  doi = {10.1145/882262.882269}
}

@inproceedings{ferrara2014magic,
  title = {The Magic Passport},
  author = {Ferrara, Matteo and Franco, Alessandro and Maltoni, Davide},
  booktitle = {ICB},
  year = {2014},
  doi = {10.1109/ICB.2014.6914129}
}

@inproceedings{deng2019arcface,
  title = {ArcFace: Additive Angular Margin Loss for Deep Face Recognition},
  author = {Deng, Jiankang and Guo, Jia and et al.},
  booktitle = {CVPR},
  year = {2019},
  doi = {10.1109/CVPR.2019.00482},
  eprint = {1801.07698},
  archivePrefix = {arXiv}
}

@inproceedings{shokri2017membership,
  title = {Membership Inference Attacks Against Machine Learning Models},
  author = {Shokri, Reza and Stronati, Marco and Song, Congzheng and Shmatikov, Vitaly},
  booktitle = {IEEE Symposium on Security and Privacy},
  year = {2017},
  doi = {10.1109/SP.2017.41},
  eprint = {1610.05820},
  archivePrefix = {arXiv}
}

@inproceedings{yeom2018privacy,
  title = {Privacy Risk in Machine Learning: Analyzing the Generalization Gap},
  author = {Yeom, Samuel and Giacomelli, Ilya and Fredrikson, Matthew and Jha, Somesh},
  booktitle = {IEEE Computer Security Foundations Symposium (CSF)},
  year = {2018},
  doi = {10.1109/CSF.2018.00027},
  eprint = {1709.01604},
  archivePrefix = {arXiv}
}

@misc{salem2019mlleaks,
  title = {ML-Leaks: Model and Data Independent Membership Inference Attacks and Defenses},
  author = {Salem, Ahmed and Zhang, Yang and Humbert, Mathias and Berrang, Pascal and Fritz, Mario and Backes, Michael},
  year = {2019},
  eprint = {1806.01246},
  archivePrefix = {arXiv}
}

@inproceedings{carlini2022firstprinciples,
  title = {Membership Inference Attacks From First Principles},
  author = {Carlini, Nicholas and Liu, Chang and Erlingsson, {\'U}lfar and Kos, Jernej and Song, Dawn},
  booktitle = {USENIX Security},
  year = {2022},
  eprint = {2112.03570},
  archivePrefix = {arXiv}
}

@inproceedings{nasr2019comprehensive,
  title = {Comprehensive Privacy Analysis of Deep Learning: Passive and Active White-box Inference Attacks},
  author = {Nasr, Milad and Shokri, Reza and Houmansadr, Amir},
  booktitle = {IEEE Symposium on Security and Privacy},
  year = {2019},
  doi = {10.1109/SP.2019.00065},
  eprint = {1812.00910},
  archivePrefix = {arXiv}
}

@inproceedings{abadi2016deep,
  title = {Deep Learning with Differential Privacy},
  author = {Abadi, Martin and Chu, Andy and Goodfellow, Ian and McMahan, H. Brendan and Mironov, Ilya and Talwar, Kunal and Zhang, Li},
  booktitle = {ACM CCS},
  year = {2016},
  doi = {10.1145/2976749.2978318},
  eprint = {1607.00133},
  archivePrefix = {arXiv}
}

@inproceedings{mironov2017rdp,
  title = {R{\'e}nyi Differential Privacy},
  author = {Mironov, Ilya},
  booktitle = {IEEE CSF},
  year = {2017},
  doi = {10.1109/CSF.2017.11},
  eprint = {1702.07476},
  archivePrefix = {arXiv}
}

@misc{celeba2015,
  title = {CelebA Dataset},
  author = {Liu, Ziwei and Luo, Ping and Wang, Xiaogang and Tang, Xiaoou},
  year = {2015},
  howpublished = {http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html}
}

@misc{ffhq2019,
  title = {Flickr-Faces-HQ (FFHQ) Dataset},
  author = {Karras, Tero and Laine, Samuli and Aila, Timo},
  year = {2019},
  howpublished = {https://github.com/NVlabs/ffhq-dataset}
}
```
