import os
import sys
import json
import yaml
import torch
import argparse
from pathlib import Path
from datetime import datetime

# Ajouter le répertoire parent au chemin pour les imports
sys.path.append(str(Path(__file__).parent.parent))

def load_config(config_path):
    """Charge la configuration à partir d'un fichier YAML."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def setup_experiment(config):
    """Configure l'environnement pour l'expérience."""
    # Créer le répertoire de sortie
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(f"outputs/leaffeat/exp_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Sauvegarder la configuration
    with open(output_dir / "config.yaml", 'w') as f:
        yaml.dump(config, f)
    
    return output_dir

def main():
    parser = argparse.ArgumentParser(description="Exécuter une expérience LeafFeat")
    parser.add_argument('--config', type=str, default='configs/experiment.yaml',
                      help='Chemin vers le fichier de configuration')
    args = parser.parse_args()
    
    # Charger la configuration
    config = load_config(args.config)
    
    # Configurer l'expérience
    output_dir = setup_experiment(config)
    print(f"Démarrage de l'expérience. Les résultats seront enregistrés dans : {output_dir}")
    
    # Ici, vous ajouterez le code pour l'entraînement et l'évaluation
    # Par exemple :
    # - Charger les données
    # - Initialiser le modèle
    # - Entraîner avec DP-SGD
    # - Évaluer la performance
    # - Effectuer l'attaque MIA
    
    # Sauvegarder les résultats
    results = {
        'accuracy': 0.0,  # Remplacer par les vraies métriques
        'privacy_metrics': {},
        'config': config
    }
    
    with open(output_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("Expérience terminée avec succès!")

if __name__ == "__main__":
    main()
