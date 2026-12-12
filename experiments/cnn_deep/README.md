# CNN résiduel profond

Cet essai reprend le CNN affine en passant de 3 à 27 blocs résiduels. La largeur reste à 32 canaux et le niveau de bruit est injecté par normalisation conditionnelle affine. Le modèle compte 56 convolutions et 614 049 paramètres.

## Résultats

| Modèle | Époques | Paramètres | FID ↓ | MSE EDM ↓ | PSNR à σ = 1 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN profond affine | 50 | 614 049 | 30,68 | 0,14528 | 20,92 dB |
| CNN affine, 3 blocs | 50 | 68 769 | 86,14 | 0,17007 | 19,64 dB |
| U-Net affine | 5 | 614 465 | 46,84 | 0,16149 | 20,40 dB |

Le CNN profond réduit le FID de 64,4 % et la MSE de reconstruction à σ = 1 de 25,5 % par rapport au petit CNN. Il obtient aussi les meilleurs scores globaux parmi les trois checkpoints disponibles.

La comparaison avec le U-Net reste descriptive : le U-Net n'a été entraîné que 5 époques et les environnements historiques diffèrent. Une seule seed d'entraînement est disponible. Le meilleur checkpoint du CNN profond correspond à l'époque 50 ; cela ne garantit pas que la convergence soit complète.

À fort bruit, le meilleur score global ne signifie pas une supériorité sur chaque classe. À σ = 5, le petit CNN reconstruit mieux les sandales et le U-Net reconstruit mieux les sneakers que le CNN profond.

## Figures

![Pertes entraînement et validation](comparison/losses.png)

![Générations avec le même bruit initial](comparison/samples.png)

## Protocole

- FashionMNIST : 50 000 images train, 10 000 validation, puis test officiel indépendant de 10 000 images.
- Adam, learning rate 0,001, batch train 32, seed train 42, split seed 42.
- Évaluation : batch 64, seed 1234, Euler 50 pas, rho 7, sigma min/max 0,002/80.
- Reconstruction aux sigmas 0,05 ; 0,2 ; 0,5 ; 1 ; 5, sans clipping pour les erreurs.
- FID Inception 2048 : images 32 × 32 avec padding, conversion uint8 et gris répété en RGB.
- Les grilles supplémentaires à 25/50/100 pas ne constituent pas des mesures FID pour chacun de ces nombres de pas.

## Fichiers

- `comparison/` : courbes, générations alignées, tableau et configuration de comparaison.
- `detailed/summary.csv` : scores et budget de chaque checkpoint.
- `detailed/by_class.csv` : erreurs et effectifs par classe et niveau de bruit.
- `detailed/paired_reconstruction.csv` : delta = MSE(run) - MSE(reference), avec IC bootstrap sur les images. Un delta négatif favorise `run` ; ces IC ne décrivent pas l'incertitude entre entraînements.
- `reference_evaluations/` : évaluations test des deux anciens checkpoints, distinctes de leurs évaluations historiques.
- `run_manifest.json` : paramètres et environnement de l'exécution originale, conservés tels quels.

Les résultats mesurés n'ont pas été réécrits pendant le rangement. Les chemins absolus des fichiers bruts indiquent leur emplacement lors de l'exécution originale.

Les poids du nouveau CNN profond et son dossier d'évaluation individuel ne sont pas inclus dans les fichiers reçus. Ils doivent être conservés séparément pour pouvoir recharger exactement le modèle et vérifier son protocole individuel. Les anciens poids et résultats présents dans `results/` ne sont pas remplacés.

## Reproduire

Depuis la racine du dépôt, avec les dépendances installées et CUDA disponible :

```bash
python train_deep.py --epochs 50 --num-blocks 27 --conditioning affine --batch-size 32 --learning-rate 0.001 --seed 42 --split-seed 42 --device cuda --output-dir results/cnn_deep_seed42
python sample.py --checkpoint results/cnn_deep_seed42/best.pt --steps 50 --n-images 16 --seed 42 --device cuda
python evaluate.py --checkpoint results/cnn_deep_seed42/best.pt --split test --n-images 10000 --batch-size 64 --steps 50 --seed 1234 --fid --device cuda --output-dir results/cnn_deep_seed42/evaluation_test
```

`train_deep.py` est une version recentrée sur le CNN du lanceur utilisé pour cette expérience : options U-Net retirées, calculs d'apprentissage conservés. La reprise vérifie le code et la configuration ; les checkpoints de l'ancien lanceur doivent être repris avec ce lanceur d'origine. Le chargement de leurs poids pour générer reste compatible avec `sample.py`.
