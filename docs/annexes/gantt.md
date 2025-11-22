# Gantt (12 semaines, 2 ETP)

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
