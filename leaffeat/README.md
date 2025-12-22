# LeafFeat - Branche d'expérimentation

Cette branche contient le code expérimental pour l'évaluation des techniques de confidentialité différentielle dans la synthèse d'identités faciales.

## Structure

```
leaffeat/
├── configs/               # Fichiers de configuration
│   └── experiment.yaml    # Configuration principale
├── outputs/               # Résultats des expériences
└── train.py               # Script principal d'entraînement
```

## Utilisation

1. Activer l'environnement virtuel :
   ```bash
   # Sur Linux/macOS
   source venv/bin/activate
   
   # Sur Windows
   .\venv\Scripts\activate
   ```

2. Installer les dépendances :
   ```bash
   pip install -r ../requirements.txt
   ```

3. Exécuter l'expérience :
   ```bash
   python train.py --config configs/experiment.yaml
   ```

## Configuration

Modifiez `configs/experiment.yaml` pour ajuster les paramètres d'expérimentation, notamment :

- `dataset` : Configuration des données d'entrée/sortie
- `training` : Paramètres d'entraînement et de confidentialité différentielle
- `mia` : Configuration des attaques par inférence d'appartenance

## Résultats

Les résultats sont enregistrés dans le dossier `outputs/leaffeat/` avec un horodatage pour chaque exécution.
