# Projet PA-Diff

## Contexte du projet
PA-Diff est l’implémentation d’un modèle de restauration d’images sous-marines basé sur un modèle de diffusion physique et un transformeur. Le travail reprend l’article :

> Learning A Physical-aware Diffusion Model Based on Transformer for Underwater Image Enhancement
> Chen Zhao, Chenyu Dong, Weiling Cai

Le projet vise à restaurer des images sous-marines en combinant :
- une estimation physique de la lumière ambiante et de la transmission,
- une branche de reconstruction implicite (`INR`),
- un réseau de diffusion conditionné par ces informations physiques.

## Structure du code
- `train.py` : script principal d’entraînement.
- `infer.py` : script d’inférence standard.
- `config/underwater.json` : configuration du modèle, des datasets et des chemins.
- `data/` : préparation et chargement des datasets (UIEB, LSUI, etc.).
- `model/` : définition du modèle DDPM et des composants du transformeur.
- `core/` : logger, métriques, utilitaires.
- `experiments_train/` : dossiers d’entraînement et checkpoints.
- `results/` : sorties d’inférence.
- `tools/run_full_ui_eval.py` : script ajouté pour évaluer les 90 images UIEB.

## état d’avancement
### Entraînement
- L’entraînement est terminé.
- Checkpoint final sauvegardé :
  - `experiments_train/Pa-Diff_260609_024251/checkpoint/I100000_E250_gen.pth`
  - `experiments_train/Pa-Diff_260609_024251/checkpoint/I100000_E250_opt.pth`
- Le journal d’entraînement (`training_log.txt`) montre bien la fin de l’entraînement et les validations jusqu’à l’itération 100000.

### Évaluation UIEB
- Une évaluation complète a été lancée sur les 90 images de test UIEB.
- Le dossier d’évaluation complet est : `results/validation_UIEB_90`.
- Résultats obtenus :
  - PSNR moyen : `9.28`
  - SSIM moyen : `0.0739`
  - LPIPS moyen : `0.8455`

### Validation antérieure
- `results/validation_I100000` contient une évaluation partielle de 10 images déjà réalisée précédemment.
- `results/validation_UIEB_90` était vide avant la dernière exécution ; elle contient maintenant les 90 résultats.

## Modifications apportées

### Correctifs et ajouts
- Ajout du script `tools/run_full_ui_eval.py` pour exécuter une évaluation complète sur UIEB.
- Correction du parsing d’arguments pour `core.logger.parse()` dans ce script :
  - ajout de `phase`, `gpu_ids`, `enable_wandb`, `debug` quand manquants.
- Prise en charge de `PYTHONPATH=.` pour importer les modules locaux `core`, `data`, `model`.
- Ajout d’un override `opt['datasets']['val']['data_len'] = -1` pour utiliser le jeu de validation complet.
- Correction de la conversion des images SR/HR avant le calcul de PSNR et SSIM.
- Correction du calcul LPIPS pour construire des tenseurs valides en entrée du calculateur.

### Observations de débogage
- Le pipeline d’évaluation initial utilisait par défaut `datasets.val.data_len = 10` dans `config/underwater.json`.
- Une première exécution avait généré uniquement 10 images dans `results/validation_I100000`.
- Le script d’évaluation a aussi rencontré un problème de dimension des images SR vs HR, corrigé par redimensionnement.
- Le calcul LPIPS initial utilisait des tenseurs de forme incorrecte, corrigé par conversion explicite à partir des images prétraitées.

## Utilisation recommandée
### Évaluation complète
```bash
cd /Users/creptusjacob/PA-Diff
PYTHONPATH=. python3 tools/run_full_ui_eval.py \
  -c config/underwater.json \
  --checkpoint experiments_train/Pa-Diff_260609_024251/checkpoint/I100000_E250 \
  --save_dir results/validation_UIEB_90 \
  --num_workers 0
```

### Vérifier les métriques
- `results/validation_UIEB_90/metrics_summary.csv`

## Notes importantes
- Le fichier `README.md` original est restauré et inchangé.
- `ProjetPA-Diff.md` contient le résumé opérationnel et le suivi des modifications réalisés dans cette session.

## Prochaines étapes possibles
- comparer les résultats obtenus avec les chiffres du papier (UIEB page 9),
- ajouter un script de comparaison automatisé entre les résultats et le papier,
- stabiliser `infer.py` pour gérer proprement `--save_dir` et charger des checkpoints flexibles.
