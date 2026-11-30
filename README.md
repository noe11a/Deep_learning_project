# Génération FashionMNIST : baseline, additive, affine

Le projet entraîne un débruiteur EDM puis génère des images par Euler.
Le conditionnement porte sur le **niveau de bruit**, pas sur la classe du vêtement.
Les notebooks restent des références : aucun script ne dépend d'eux.

## Installation et dossier de travail

Ouvrir un terminal **dans Deep_learning_project**, le dossier contenant train.py.
Python >= 3.10. Dans PowerShell, avec le venv existant :

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Si l'activation est bloquée, remplacer `python` dans les commandes par
`.\.venv\Scripts\python.exe`. Sur Colab, installer les dépendances puis utiliser
les mêmes commandes précédées de `!` dans une cellule, depuis le dossier du projet.
`--device auto` choisit CUDA si disponible, sinon CPU. `--device cuda` échoue
explicitement si CUDA est indisponible. Le venv local vérifié est CPU uniquement.
Le premier chargement télécharge FashionMNIST dans `data/` si nécessaire.

## 1. Entraîner les trois références

Premier essai : 5 epochs, mêmes hyperparamètres pour les trois variantes.
Pour une comparaison plus aboutie, utiliser ensuite 20 epochs dans trois NOUVEAUX
dossiers (par exemple `results/reference20/baseline`, etc.). Cinq epochs ne
suffisent pas à conclure sur la qualité finale.

```powershell
python train.py --architecture baseline --epochs 5 --batch-size 32 --learning-rate 0.001 --seed 42 --output-dir results/reference/baseline
python train.py --architecture conditioned --conditioning additive --epochs 5 --batch-size 32 --learning-rate 0.001 --seed 42 --output-dir results/reference/additive
python train.py --architecture conditioned --conditioning affine --epochs 5 --batch-size 32 --learning-rate 0.001 --seed 42 --output-dir results/reference/affine
```

Architecture commune par défaut : `--nb-channels 32 --num-blocks 3 --cond-channels 32`.
Les trois dossiers sont indépendants. Les commandes refusent d'écraser un dossier
non vide. Sans `--output-dir`, le nom contient la variante, la seed et les epochs ;
pour changer un autre paramètre, donner explicitement un nouveau dossier.

Dans chaque expérience :

| Fichier | Contenu |
| --- | --- |
| `config.json` | Architecture, conditionnement, paramètres, seeds, sigma_data, appareil |
| `loss.csv` | MSE EDM train/validation et durée par epoch |
| `metrics.json` | Meilleure epoch, pertes finales, temps total, nombre de paramètres |
| `epoch_001.pt`, etc. | Poids et configuration à chaque epoch |
| `last.pt` | Dernière epoch |
| `best.pt` | Epoch avec la plus petite perte de validation |
| `baseline.pt`, `additive.pt` ou `affine.pt` | Copie de best.pt propre à cette expérience |

Ces checkpoints servent à générer et évaluer ; ils ne contiennent pas l'état
Adam pour reprendre exactement un entraînement interrompu.
**L'ancien `results/baseline.pt` est conservé**, sans modification. Son split
historique n'est pas enregistré : ne pas l'utiliser comme référence quantitative
contrôlée face aux nouveaux entraînements. Il reste utilisable avec sample.py.

## 2. Générer et observer

```powershell
python sample.py --checkpoint results/reference/baseline/best.pt --steps 50 --n-images 16 --seed 42
python sample.py --checkpoint results/reference/additive/best.pt --steps 50 --n-images 16 --seed 42
python sample.py --checkpoint results/reference/affine/best.pt --steps 50 --n-images 16 --seed 42
```

Résultats dans chaque dossier `samples/best_steps50_seed42/` :
`generated_images.png`, `denoising_steps.png`, `sampling_config.json`.
Même seed, même nombre d'images et mêmes paramètres = même bruit initial pour
comparer visuellement les modèles. Le clipping [-1,1] concerne l'affichage.

Ancien modèle, immédiatement, sans nouvel entraînement :

```powershell
python sample.py --checkpoint results/baseline.pt --n-images 16 --steps 50 --seed 42
```

## 3. Évaluer les images et le débruitage

`instructions.ipynb` demande explicitement le **FID**. L'évaluation utilise
Inception 2048 de torchmetrics/torch-fidelity. Première exécution : téléchargement
des poids Inception (internet requis). Gris répété en RGB, conversion uint8,
padding 32x32 conservé ; redimensionnement Inception géré par la bibliothèque.
Documentation : https://lightning.ai/docs/torchmetrics/stable/image/frechet_inception_distance.html

```powershell
python evaluate.py --checkpoint results/reference/baseline/best.pt --n-images 1000 --batch-size 64 --steps 50 --seed 1234 --fid
python evaluate.py --checkpoint results/reference/additive/best.pt --n-images 1000 --batch-size 64 --steps 50 --seed 1234 --fid
python evaluate.py --checkpoint results/reference/affine/best.pt --n-images 1000 --batch-size 64 --steps 50 --seed 1234 --fid
```

Chaque expérience reçoit `evaluation/metrics.json` :

| Mesure | Interprétation |
| --- | --- |
| `edm_mse` | Erreur sur la cible normalisée EDM ; plus bas = mieux |
| `denoising[].mse` | Erreur du débruiteur complet à sigma fixé ; plus bas = mieux |
| `denoising[].psnr_db` | PSNR global sur [-1,1], sans clipping ; plus haut = mieux |
| `fid` | Distance entre distributions d'images réelles/générées ; plus bas = mieux |

Les sigmas évalués sont 0.05, 0.2, 0.5, 1 et 5 (modifiables via `--sigmas`).
MSE/PSNR évaluent la reconstruction d'images bruitées, pas à eux seuls la qualité
de génération. Le FID complète ces mesures et l'inspection visuelle ; Inception
est moins adapté aux petits vêtements gris qu'aux photographies naturelles.
Comparer uniquement des FID obtenus avec le même protocole.

1000 images : exploration. Pour les résultats du rapport, utiliser 10000 images
réelles de validation et 10000 générées, mêmes paramètres pour les trois modèles,
et si possible plusieurs seeds d'entraînement. Le FID sur peu d'images est instable.
Pour ce second passage, utiliser par exemple `--n-images 10000 --output-dir
results/reference/baseline/evaluation_final` puis le même schéma pour les deux autres.
Retirer `--fid` pour une vérification rapide du débruitage sans générer 1000 images
(`fid` vaudra null). Les données utilisées sont celles de validation, pas un test
final indépendant ; la sélection de best.pt utilise déjà cette validation.

## 4. Comparer en une commande

```powershell
python compare.py results/reference/baseline results/reference/additive results/reference/affine --output-dir results/reference/comparison
```

Dans `results/reference/comparison/` :

- `losses.png` : deux panneaux séparés train / validation, une couleur par expérience.
- `summary.csv` : pertes, temps, paramètres, FID, MSE et PSNR par sigma si évalués.
- `samples.png` : les trois générations alignées, avec le même bruit initial.
- `comparison_config.json` : paramètres de la comparaison visuelle.

La grille utilise best.pt, 8 images, 50 pas et seed 42 par défaut. La métrique FID
a ses propres paramètres enregistrés dans evaluation/metrics.json. Les protocoles
d'évaluation incompatibles sont refusés ; les différences d'entraînement sont signalées.
Sans evaluate.py, la comparaison fonctionne avec les pertes et les images ; les
colonnes d'évaluation absentes restent vides. Pour `evaluation_final`, ajouter
`--evaluation-name evaluation_final`. Pour seulement tracer les pertes :

```powershell
python plot_losses.py results/reference/baseline results/reference/additive results/reference/affine --output results/reference/losses.png
```

## 5. Faire évoluer les paramètres

Conserver `results/reference/` et créer un dossier par variante expérimentale.
Changer UN paramètre à la fois ; conserver split, seed, batch-size et budget
d'entraînement pour isoler son effet. Exemples :

```powershell
python train.py --architecture conditioned --conditioning affine --epochs 5 --learning-rate 0.0003 --output-dir results/lr_0003/affine
python train.py --architecture conditioned --conditioning affine --epochs 5 --zero-init --output-dir results/zero_init/affine
```

`--zero-init` est l'évolution d'initialisation suggérée par les consignes : conv2
et conv_out à zéro. Autres paramètres exposés : largeur, blocs, dimension de
conditionnement. Réévaluer chaque best.pt puis comparer ses dossiers à la référence.
Pour un changement de sampling seulement, réutiliser les mêmes poids :

```powershell
python sample.py --checkpoint results/reference/affine/best.pt --steps 100 --seed 42 --n-images 16
python evaluate.py --checkpoint results/reference/affine/best.pt --steps 100 --seed 1234 --n-images 1000 --fid --output-dir results/reference/affine/evaluation_steps100
```

Pour comparer les FID de 50 et 100 pas, lire les deux metrics.json ; les comparaisons
entre architectures doivent conserver le même nombre de pas. Le split est fixé
séparément via `--split-seed 42`, même quand `--seed` change. Ordre des lots et bruit
sont reproductibles pour une même configuration et un même environnement ; pas de
garantie d'identité numérique CPU/GPU ou entre versions de PyTorch.

## Fichiers et vérifications

- `model.py` : baseline sans injection de c_noise (volontaire).
- `model_cond.py` : injection additive ou affine ; vos explications sont conservées.
- `edm.py`, `loss.py`, `data.py` : coefficients, objectif, données partagés.
- `train.py`, `sample.py` : entraînement et génération.
- `evaluate.py`, `compare.py` : les deux nouveaux points d'entrée.
- `plot_losses.py` : tracé simplifié, également appelé par compare.py.
- `test_fonctions.py`, `test_gen_train.py` : vérifications techniques existantes,
  adaptées aux trois variantes ; facultatives pour l'utilisation et supprimables.

Les notebooks n'ont pas été modifiés ou supprimés. Les scripts ne les importent pas.
Le flux CLI principal est FashionMNIST ; CelebA reste un helper optionnel de data.py,
non couvert par ce protocole d'évaluation.

Les poids Inception sont mis en cache dans `data/torch_hub/`.
Les essais techniques locaux sont dans `results/verification_three_models/`
(petits lots, sans valeur pour comparer la qualité) ; la génération de l'ancien
checkpoint à 50 pas est dans `results/verification_existing_baseline/`.

A faire :
- Reproduction sur les 20 epochs :
	- Entraînement sur 20 epochs
	- Generation sur 20 epochs
	- Evaluation des 3 modèles (evaluate.py)
	- Comparaison entre les 3 modèles (compare.py)
- Analyse : résultats différents sur 5 epochs et 20 epochs ou comparables ? Choix d'un modèle.

Lucie : jeudi/vendredi
- Modification du learning_rate 
	- Essayer un learning_rate 10* plus petit et 10* plus grands, en conservant les mêmes autres paramètres, sur le meilleur modèle.
- Analyser le meilleur learning_rate

Noella : jeudi/vendredi
- Avec le premier learning rate pas modifié : Initialiser la convolution in à 0
	- Evaluer les modifications 
- Avec le premier learning rate pas modifié : Initialiser la convolution out à 0
	- Evaluer les modifications


- Avec tous les paramètres de base, largeur de 64.

- Avec les meilleurs paramètres - tester différentes étapes d'Euler sans réentrainer (25,50,75,100)
	- Ici, éventuellement : si on choisit un nb d'étape spécifique, on peut tester avec un autre rho (type rho=3)