# Génération de vêtements par diffusion EDM

Ce projet étudie la génération d’images FashionMNIST avec un modèle de diffusion inspiré de Karras et al., *Elucidating the Design Space of Diffusion-Based Generative Models* (EDM, 2022). Nous comparons le conditionnement sur le niveau de bruit, une architecture U-Net et un CNN résiduel plus profond.

La branche **`main`** est la version de référence pour le rendu. 

## Méthode

Les images sont complétées de 28 × 28 à 32 × 32 pixels et normalisées dans [-1, 1]. Le jeu d’apprentissage est partagé en 50 000 images d’entraînement et 10 000 de validation ; le test officiel contient 10 000 autres images.

À l’entraînement, on tire un niveau de bruit $\sigma$ selon une loi log-normale et on forme $x = y + \sigma\epsilon$, où $y$ est l’image propre et $\epsilon$ un bruit gaussien standard. Le réseau $F_\theta$ reçoit $c_{\mathrm{in}}x$ et $c_{\mathrm{noise}} = \log(\sigma)/4$. Dans les variantes conditionnées, ce niveau de bruit est transformé en un vecteur (*embedding*) qui module les blocs du réseau. La MSE compare la prédiction du réseau à la cible $\frac{y - c_{\mathrm{skip}}x}{c_{\mathrm{out}}}$.

Le débruiteur complet est défini par

$$
D_\theta(x,\sigma) =
c_{\mathrm{skip}}x +
c_{\mathrm{out}} F_\theta(c_{\mathrm{in}}x, c_{\mathrm{noise}}).
$$

La génération part d’un bruit gaussien et applique la méthode d’Euler le long d’une suite de niveaux de bruit décroissants, jusqu’à $\sigma = 0$. Les équations et les consignes initiales sont dans [instructions.ipynb](instructions.ipynb).

## Démarche et observations

1. **Baseline et pipeline.** Le CNN fourni comporte trois blocs résiduels. Son embedding du bruit n’est pas utilisé dans les blocs. Nous avons construit l’entraînement EDM, la sélection sur validation, la génération et l’évaluation.
2. **Conditionnements additif et affine.** L’additif ajoute un décalage dépendant du bruit après BatchNorm ; l’affine prédit une échelle et un décalage. À 20 époques, leurs FID sont respectivement 120,18 et 110,12, contre 133,79 pour la baseline, avec le même protocole de validation.
3. **Choix de l’affine.** Le résultat à 20 époques et la meilleure MSE EDM motivent ce choix pour la suite. Ce n’est pas une supériorité systématique : à 50 époques, l’additif a un FID légèrement inférieur (107,82 contre 108,70).
4. **U-Net.** Deux descentes de résolution et les connexions entre encodeur et décodeur combinent les caractéristiques à plusieurs échelles. À cinq époques, son FID de validation passe à 69,23 contre 124,96 pour le CNN affine. Il contient toutefois presque neuf fois plus de paramètres.
5. **CNN profond.** Nous passons de 3 à 27 blocs affines, à largeur constante, pour approcher le nombre de paramètres du U-Net. Sur test à 50 époques, le CNN profond obtient un FID de 30,68 et le U-Net 26,72. La profondeur améliore nettement le petit CNN, mais ne rejoint pas le U-Net sur cette mesure.
6. **Nombre de pas d’Euler.** Un même CNN affine à 64 canaux est évalué de 10 à 120 pas, sans réentraînement. Le FID diminue avec le nombre de pas, avec des gains de plus en plus faibles et un temps de génération croissant.
---
Pour générer des example avec le U-Net à partir des poids fournis, voir [Générer avec le modèle préentraîné](#générer-avec-le-modèle-préentraîné).
## Résultats

### Validation : 1 000 images réelles et 1 000 générées

Les tableaux historiques utilisent 50 pas d’Euler, `rho=7`, sigma de 80 à 0,002, un batch d’évaluation de 64 et la seed 1234. Le split utilise la seed 42. Le FID utilise Inception 2048, avec images paddées, conversion uint8 et gris répété en RGB. Les anciens JSON ne nomment pas le split ; il s’agit de la validation utilisée par le script historique. Les groupes à 5, 20 et 50 époques ont des budgets d’entraînement distincts.

| Modèle | Blocs résiduels | Paramètres | Époques | FID ↓ | MSE EDM ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN baseline | 3 | 56 481 | 20 | 133,79 | 0,19409 |
| CNN additif | 3 | 62 817 | 20 | 120,18 | 0,17332 |
| CNN affine | 3 | 68 769 | 20 | 110,12 | 0,17112 |
| CNN baseline | 3 | 56 481 | 50 | 133,77 | 0,18844 |
| CNN additif | 3 | 62 817 | 50 | 107,82 | 0,17154 |
| CNN affine | 3 | 68 769 | 50 | 108,70 | 0,17005 |
| CNN affine | 3 | 68 769 | 5 | 124,96 | 0,17821 |
| U-Net affine | 7 | 614 465 | 5 | 69,23 | 0,16113 |

Le U-Net a trois blocs au goulot et quatre dans l’encodeur/décodeur : `--num-blocks 3` donne donc sept blocs au total.
Sources : [20 époques](results/20_epoques/comparison/summary.csv), [50 époques](results/50_epoques/comparison/summary.csv), [comparaison à 5 époques](results/unet_5_epoques/comparison/summary.csv).

![Baseline, additif et affine à 20 époques : même bruit initial](results/20_epoques/comparison/samples.png)

### Comparaison finale à 50 époques : test officiel

Les trois modèles ont été entraînés pendant 50 époques. Leurs meilleurs checkpoints sont évalués sur les mêmes 10 000 images de test et 10 000 images générées, avec le même protocole : batch 64, seed 1234, Euler à 50 pas, `rho=7`, sigma de 80 à 0,002 et Inception 2048. Les empreintes SHA-256 des poids correspondent aux évaluations enregistrées. Ces FID ne se comparent pas directement aux FID de validation sur 1 000 images du tableau précédent.

| Modèle | Blocs | Paramètres | FID ↓ | MSE EDM ↓ | Temps d’entraînement |
| --- | ---: | ---: | ---: | ---: | --- |
| CNN affine | 3 | 68 769 | 86,14 | 0,17007 | 23,7 min, CUDA |
| CNN profond affine | 27 | 614 049 | 30,68 | 0,14528 | 110,2 min, T4 |
| U-Net affine | 7 | 614 465 | **26,72** | 0,15050 | 35,9 min, T4 |

À nombre de paramètres proche, le U-Net garde le meilleur FID. Le CNN profond réduit nettement l’écart avec le petit CNN, mais son entraînement enregistré est plus long. Ces durées proviennent d’exécutions distinctes et ne constituent pas un benchmark contrôlé. Le CNN profond a une meilleure MSE EDM et un PSNR à sigma=1 légèrement supérieur au U-Net (20,92 contre 20,84 dB). Reconstruction et génération mesurent des propriétés différentes.

[Tableau complet](results/comparison_test_50_epoques/summary.csv) · [Configuration de la comparaison](results/comparison_test_50_epoques/comparison_config.json).
Les protocoles individuels sont dans les dossiers `evaluation_test_n10000_steps50/` du [CNN affine](results/50_epoques/affine/evaluation_test_n10000_steps50/metrics.json), du [CNN profond](results/cnn_deep/cnn_B27_seed42/evaluation_test_n10000_steps50/metrics.json) et du [U-Net](results/unet_50_epoques/unet_affine/evaluation_test_n10000_steps50/metrics.json).

![Comparaison finale : CNN affine, CNN profond et U-Net, entraînés 50 époques ; même bruit initial](results/comparison_test_50_epoques/samples.png)

![Courbes d’apprentissage des trois modèles à 50 époques](results/comparison_test_50_epoques/losses.png)

Les courbes de validation utilisent une seed de bruit de 242 pour le petit CNN et de 1234 pour les deux autres modèles. Les métriques du tableau final utilisent toutes la seed 1234. La grille ci-dessus est générée sur CPU avec la seed 42 ; les FID restent ceux des évaluations CUDA d’origine.

Le U-Net à cinq époques obtient un FID test de 46,84 : ce résultat historique reste dans [son dossier d’évaluation](results/unet_5_epoques/unet_affine/evaluation_test_n10000_steps50/metrics.json) et dans [l’ancienne comparaison](results/cnn_deep/comparison/summary.csv), qui mélange des budgets de 5 et 50 époques.

![Progression du débruitage du CNN profond, 50 pas d’Euler](results/cnn_deep/cnn_B27_seed42/samples/best_a397d92f1a_steps50_seed42/denoising_steps.png)

### Étude d’Euler

Sur le même checkpoint affine à **64 canaux**, les FID de validation à 10 / 20 / 50 / 70 / 100 / 120 pas sont 114,45 / 99,99 / 94,31 / 93,55 / 92,86 / 92,55. Sur T4, générer 1 000 images prend 1,66 s à 10 pas, 8,45 s à 50 et 20,24 s à 120, hors échauffement et calcul du FID. Cinquante pas donnent ici un compromis utile. Cette étude porte sur un autre modèle que les CNN à 32 canaux des tableaux.
[Mesures](results/euler_evaluation/summary.csv) · [Protocole](results/euler_evaluation/protocol.json). Le checkpoint de cette étude n’est pas présent dans ce dépôt.

![Exemples à 10 pas d’Euler](results/euler_evaluation/samples_010_steps.png)
![Même bruit initial à 120 pas d’Euler](results/euler_evaluation/samples_120_steps.png)

## Conclusion

L’injection du bruit améliore la baseline. L’affine est un choix utile pour la suite, sans dominer l’additif sur toutes les mesures. Le U-Net apporte un gain important, associé aussi à une capacité supérieure. À nombre de paramètres proche, empiler 27 blocs améliore le CNN mais le U-Net conserve le meilleur FID à 50 époques. Augmenter les pas d’Euler améliore encore la génération, avec des rendements décroissants.

Une seule seed d’entraînement est disponible pour chaque configuration. Les différences d’environnement, de budget et de sélection du meilleur checkpoint limitent les conclusions. Le FID sur de petits vêtements gris complète les images et les pertes ; il ne résume pas à lui seul leur qualité.

## Utilisation

Depuis `Deep_learning_project`, avec Python >= 3.10 et un environnement contenant les dépendances : `python -m pip install -r requirements.txt`.
Le premier chargement télécharge FashionMNIST ; `--fid` peut télécharger les poids Inception. `--device auto` choisit CUDA si disponible, sinon CPU. Choisir des dossiers de sortie vides pour préserver les expériences existantes.

```powershell
python train.py --architecture baseline --epochs 5 --output-dir results/nouveau_baseline
python train.py --architecture conditioned --conditioning additive --epochs 5 --output-dir results/nouveau_additif
python train.py --architecture conditioned --conditioning affine --epochs 5 --output-dir results/nouveau_affine
python train.py --architecture conditioned --conditioning affine --unet --epochs 5 --output-dir results/nouveau_unet
python train.py --architecture conditioned --conditioning affine --num-blocks 27 --epochs 50 --output-dir results/nouveau_cnn_profond
python sample.py --checkpoint results/cnn_deep/cnn_B27_seed42/best.pt --steps 50 --n-images 16 --seed 42 --output-dir results/nouvelles_images
python evaluate.py --checkpoint results/unet_50_epoques/unet_affine/best.pt --split test --n-images 10000 --batch-size 64 --steps 50 --seed 1234 --fid --output-dir results/nouvelle_evaluation
python compare.py results/50_epoques/affine results/cnn_deep/cnn_B27_seed42 results/unet_50_epoques/unet_affine --evaluation-name evaluation_test_n10000_steps50 --output-dir results/nouvelle_comparaison_finale
python tests.py
```

Les entraînements utilisent par défaut Adam à 0,001, des batches de 32, 32 canaux, trois blocs, un embedding de dimension 32 et les seeds train/split 42. `--zero-init` initialise `conv2` et `conv_out` à zéro. `train.py` est le point d’entrée pour les nouveaux entraînements ; il ne reprend pas l’état Adam. Le lanceur historique utilisait une seed de validation de 1234, contre `seed + 200` dans `train.py`, et fixait les options de déterminisme cuDNN. Ces commandes ne promettent pas de reproduire à l’identique les anciens runs. La configuration du CNN profond conserve le commit de base et l’empreinte des sources du lanceur Colab, disponible dans l’archive d’origine conservée séparément.
---
### Générer avec le modèle préentraîné

Depuis la racine du dépôt, lancez cette commande pour générer 16 images avec le U-Net affine entraîné pendant 50 époques.

```bash
python sample.py --checkpoint results/unet_50_epoques/unet_affine/best.pt --steps 50 --n-images 16 --seed 42 --output-dir results/nouvelles_images_unet
```

Le dossier de sortie contient `generated_images.png`, la grille des images finales, et `denoising_steps.png`, qui montre leur progression pendant le débruitage.
---
| Fichier ou dossier | Rôle |
| --- | --- |
| `model.py`, `model_cond.py` | Baseline, conditionnements, CNN profond et U-Net |
| `data.py`, `edm.py`, `loss.py` | Données, bruitage, coefficients et objectif EDM |
| `train.py`, `sample.py` | Entraînement et génération |
| `evaluate.py`, `compare.py` | Métriques et comparaison des expériences |
| `compare_euler_steps.py` | Étude des pas sur un checkpoint affine à 64 canaux |
| `tests.py` | Dimensions, loss, gradients, Adam, sauvegarde et sampling sur données artificielles |
| [results/](results/README.md) | Tous les résultats, configurations, figures et checkpoints disponibles |

La MSE EDM mesure l’erreur sur la cible du réseau. La MSE de reconstruction et le PSNR concernent `D_theta` sur de vraies images bruitées ; le PSNR utilise la plage d’intensité 2, donc `10 log10(4/MSE)`. Le FID compare les distributions réelle et générée après accumulation de tous les batches.
