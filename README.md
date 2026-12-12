# Génération FashionMNIST par diffusion avec CNN et U-Net

Le projet entraîne un débruiteur EDM puis génère des images par Euler.
Les variantes conditionnées injectent le **niveau de bruit** dans les blocs du réseau.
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

Les trois références CNN ont été entraînées avec les mêmes hyperparamètres.
Les comparaisons à [20 époques](results/20_epoques/comparison/summary.csv) et à
[50 époques](results/50_epoques/comparison/summary.csv) sont déjà disponibles.
Les commandes ci-dessous reproduisent les essais à cinq époques. Pour les relancer,
choisir des dossiers de sortie vides.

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
| `<variante>.pt` | Copie de `best.pt` propre à cette expérience |

Ces checkpoints servent à générer et évaluer ; ils ne contiennent pas l'état
Adam pour reprendre exactement un entraînement interrompu.
**L'ancien `results/baseline.pt` est conservé**, sans modification. Son split
historique n'est pas enregistré : ne pas l'utiliser comme référence quantitative
contrôlée face aux nouveaux entraînements. Il reste utilisable avec sample.py.

### Entraîner un U-Net

`--unet` active l'encodeur-décodeur multirésolution (32 × 32 → 16 × 16 → 8 × 8, puis retour
à 32 × 32) avec des connexions entre encodeur et décodeur. `--num-blocks` fixe le
nombre de blocs résiduels au goulot du U-Net. Les variantes sont les suivantes.

| Options | Variante |
| --- | --- |
| `--architecture baseline --unet` | U-Net sans injection du niveau de bruit dans les blocs |
| `--architecture conditioned --conditioning affine --unet` | U-Net avec échelle et décalage conditionnés sur le bruit |
| `--architecture conditioned --conditioning additive --unet` | U-Net avec décalage conditionné sur le bruit |

Pour compléter la comparaison à cinq époques, seul le premier entraînement est
à lancer. La seconde commande reproduit le U-Net affine déjà évalué.

```powershell
python train.py --architecture baseline --unet --epochs 5 --nb-channels 32 --num-blocks 3 --batch-size 32 --learning-rate 0.001 --seed 42 --split-seed 42 --output-dir results/unet_baseline_5_epoques
python train.py --architecture conditioned --conditioning affine --unet --epochs 5 --nb-channels 32 --num-blocks 3 --cond-channels 32 --batch-size 32 --learning-rate 0.001 --seed 42 --split-seed 42 --output-dir results/unet_affine_5_epoques_reproduction
```

`sample.py` et `evaluate.py` reconstruisent le modèle depuis la configuration
de `best.pt`. Le flag `--unet` s'utilise dans `train.py`.

## 2. Générer et observer

```powershell
python sample.py --checkpoint results/reference/baseline/best.pt --steps 50 --n-images 16 --seed 42
python sample.py --checkpoint results/reference/additive/best.pt --steps 50 --n-images 16 --seed 42
python sample.py --checkpoint results/reference/affine/best.pt --steps 50 --n-images 16 --seed 42
python sample.py --checkpoint results/unet_baseline_5_epoques/best.pt --steps 50 --n-images 16 --seed 42
```

Résultats dans chaque dossier `samples/best_steps50_seed42/` :
`generated_images.png`, `denoising_steps.png`, `sampling_config.json`.
Pour comparer visuellement les modèles, conserver la même graine, le même nombre
d'images, les mêmes paramètres d'Euler et le même appareil. Le clipping [-1,1] concerne l'affichage.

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
python evaluate.py --checkpoint results/unet_baseline_5_epoques/best.pt --n-images 1000 --batch-size 64 --steps 50 --seed 1234 --fid --device cpu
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

Le tableau du rapport peut reprendre le protocole existant avec 1 000 images
de validation, 1 000 images générées, 50 pas d'Euler et `rho=7`. Indiquer ce
budget et la graine d'évaluation dans le rapport. Pour confirmer un résultat si
le temps le permet, réserver une évaluation avec davantage d'images aux
finalistes, avec le même protocole pour chacun. Conserver cette série dans des
dossiers d'évaluation distincts.

Sans `--fid`, le script vérifie rapidement le débruitage et enregistre
`fid: null`. Les mesures utilisent le split de validation qui sert aussi à
sélectionner `best.pt`.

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
`--evaluation-name evaluation_final`. Pour tracer les pertes, `--losses-only` lit
les fichiers `loss.csv` et produit `losses.png` dans le dossier de sortie.

```powershell
python compare.py results/reference/baseline results/reference/additive results/reference/affine --losses-only --output-dir results/reference/courbes
```

### Résultat du U-Net affine à cinq époques

| Modèle | Paramètres | Meilleure perte de validation | FID ↓ |
| --- | ---: | ---: | ---: |
| CNN affine | 68 769 | 0,17791 | 124,96 |
| U-Net affine | 614 465 | 0,16095 | 69,23 |

Les deux expériences utilisent FashionMNIST, 32 canaux de départ, Adam à
`0.001`, un batch de 32 et la graine 42. Avec le même protocole FID, le U-Net
affine gagne 55,73 points (44,6 %). Il a aussi environ neuf fois plus de
paramètres. Les deux modèles ont été entraînés sur CPU, avec des versions de
PyTorch différentes. [Tableau complet](results/unet_5_epoques/comparison/summary.csv) ·
[Images alignées sur le même bruit](results/unet_5_epoques/comparison/samples.png) ·
[Courbes de perte](results/unet_5_epoques/comparison/losses.png) ·
[Protocole FID](results/unet_5_epoques/unet_affine/evaluation/metrics.json)

Après avoir évalué le U-Net sans conditionnement, le comparer aux deux
checkpoints déjà évalués. Leurs métriques seront reprises par `compare.py`.

```powershell
python compare.py results/unet_5_epoques/affine results/unet_5_epoques/unet_affine results/unet_baseline_5_epoques --output-dir results/unet_comparaison_conditionnement --device cpu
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
- `model_cond.py` : conditionnement additif ou affine et encodeur-décodeur U-Net partagé avec la variante sans conditionnement.
- `edm.py`, `loss.py`, `data.py` : coefficients, objectif, données partagés.
- `train.py`, `sample.py` : entraînement et génération.
- `evaluate.py`, `compare.py` : les deux nouveaux points d'entrée.
- `tests/` : vérifications sur données artificielles.

Les poids Inception sont mis en cache dans `data/torch_hub/`.
Les essais techniques locaux sont dans `results/verification_three_models/`
(petits lots, sans valeur pour comparer la qualité) ; la génération de l'ancien
checkpoint à 50 pas est dans `results/verification_existing_baseline/`.

À faire selon le temps disponible

- En priorité, entraîner le U-Net sans conditionnement et additif à 5 époques avec 32 canaux et un learning rate de `0.001`.
(tester aussi 20 epoques si possible)
  - Calculer le FID et générer la grille avec le même protocole que le U-Net affine, déjà évalué à 5 époques (FID 69,23).





- Si on a le temps pour une évaluation supplémentaire, tester 25, 50 et 100 pas d'Euler sur le même checkpoint, sans réentraîner.


- Améliorations si on a le temps: Choisir un seul essai à la fois.
  - Tester 64 canaux avec un learning rate de `0.001`, ou tester `0.0003` si l'entraînement est irrégulier.
  - Tester `--zero-init` pour initialiser `conv2` dans les blocs et `conv_out` à zéro.
  - Comparer deux et trois descentes du U-Net à 5 époques 

## U-Net affine à 50 époques

Le U-Net affine utilise 32 canaux, deux descentes de résolution et trois blocs
résiduels au goulot. Il a été entraîné 50 époques sur Tesla T4 avec Adam, un taux
d’apprentissage de 0,001, un batch de 32 et les graines d’entraînement et de
split 42. Le meilleur checkpoint en validation est celui de l’époque 38.

| Modèle | Paramètres | FID ↓ | MSE EDM ↓ | PSNR à σ = 1 ↑ | Temps d’entraînement |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN profond affine de Lucie | 614 049 | 30,68 | 0,14528 | 20,92 dB | 1 h 50 min |
| U-Net affine | 614 465 | 26,72 | 0,15050 | 20,84 dB | 36 min |

Les deux FID utilisent 10 000 générations à 50 pas d’Euler et les 10 000 images
du test officiel de FashionMNIST. Sur cette graine, le U-Net obtient un FID
inférieur de 12,9 %, et le CNN profond garde l’avantage sur la MSE EDM et le
PSNR à σ = 1. Les pertes du U-Net présentent deux pics simultanés en
entraînement et en validation, aux époques 21 et 40.

- [Checkpoints et pertes du U-Net](results/unet_50_epoques/unet_affine)
- [Métriques test](results/unet_50_epoques/unet_affine/evaluation_test_n10000_steps50/metrics.json)
- [Tableau comparatif](results/unet_50_epoques/unet_affine/evaluation_test_n10000_steps50/comparaison_cnn_unet.csv)

## Expérience complémentaire : CNN profond

Le CNN affine est prolongé à 27 blocs résiduels (56 convolutions), avec 32 canaux et 50 époques. Les modèles et fonctions d’apprentissage historiques restent inchangés.

- [Résultats, protocole et commandes](experiments/cnn_deep/README.md)
- [Architecture du code et synthèse](docs/Architecture_et_resultats.pdf)
- `train_deep.py` : lanceur avec reprise pour le CNN profond.
- `analyze_results.py` : comparaisons globales, par classe et appariées.

Les ajouts à `evaluate.py` permettent de sélectionner le test officiel et d’enregistrer les erreurs individuelles ainsi que les grilles de reconstruction. `compare.py` accepte la vérification du checkpoint par SHA-256 pour que les résultats restent vérifiables après un déplacement de dossier. Le prétraitement FID, le sampling et les anciens modèles sont conservés.

## Lancer tous les tests

Depuis la racine du projet, après avoir installé les dépendances :

```bash
python3 -m unittest discover -s tests -v
```

Sous Windows, utiliser `python` si c’est le nom de l’interpréteur du venv.
Les tests utilisent des données artificielles et s’exécutent sur CPU, sans télécharger FashionMNIST.

- [Fonctions EDM, entraînement et sampling](tests/test_fonctions.py)
- [Entraînement, génération et évaluation de bout en bout](tests/test_gen_train.py)
- [Architecture du CNN profond et reprise de l’entraînement](tests/test_deep.py)
