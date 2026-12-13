# CNN résiduel profond

Cette expérience passe le CNN affine de 3 à 27 blocs résiduels, avec 32 canaux et un embedding du bruit de dimension 32. Le modèle contient 56 convolutions et 614 049 paramètres, presque autant que le U-Net affine (614 465).

## Résultats à 50 époques

Les trois checkpoints sont évalués sur le test officiel FashionMNIST : 10 000 images réelles et générées, batch 64, seed 1234, Euler à 50 pas, rho 7, sigma de 80 à 0,002, FID Inception 2048 sur images paddées en uint8 RGB.

| Modèle | FID ↓ | MSE EDM ↓ | PSNR à sigma=1 ↑ |
| --- | ---: | ---: | ---: |
| CNN affine, 3 blocs | 86,14 | 0,17007 | 19,64 dB |
| CNN profond affine, 27 blocs | 30,68 | 0,14528 | 20,92 dB |
| U-Net affine | 26,72 | 0,15050 | 20,84 dB |

Le CNN profond améliore nettement le petit CNN. Le U-Net conserve le meilleur FID, alors que le CNN profond a une meilleure MSE EDM et un PSNR légèrement supérieur à sigma=1. Ces observations portent sur une seule seed d’entraînement, avec des environnements et seeds de validation différents.

[Comparaison finale et figures](../comparison_test_50_epoques/) · [Évaluation du CNN profond](cnn_B27_seed42/evaluation_test_n10000_steps50/metrics.json).

## Organisation

- `cnn_B27_seed42/` : `best.pt`, `last.pt`, configuration, pertes, métriques d’entraînement, évaluation test et images générées.
- `comparison/` : comparaison historique avec le petit CNN à 50 époques et le U-Net à **5 époques**. Ses tableaux et figures sont conservés sans modification.
- `detailed/` : analyses historiques par classe, comparaisons appariées et intervalles bootstrap. Ces intervalles sur les images ne mesurent pas la variabilité entre entraînements.
- `run_manifest.json` : paramètres et environnement de l’exécution Colab originale.

Les évaluations test des deux références sont rangées avec leurs modèles :
`../50_epoques/affine/evaluation_test_n10000_steps50/` et
`../unet_5_epoques/unet_affine/evaluation_test_n10000_steps50/`.
Les fichiers bruts conservent leurs chemins d’origine. L’empreinte du checkpoint
dans chaque évaluation correspond aux poids conservés dans le dépôt.
Les générations à 25, 50 et 100 pas ne constituent pas des mesures FID pour chacun de ces nombres de pas.

## Utilisation

Depuis la racine du dépôt, pour générer avec le modèle entraîné :

```powershell
python sample.py --checkpoint results/cnn_deep/cnn_B27_seed42/best.pt --steps 50 --n-images 16 --seed 42 --output-dir results/nouvelles_images_cnn_profond
```

Pour un nouvel entraînement :

```powershell
python train.py --architecture conditioned --conditioning affine --num-blocks 27 --epochs 50 --batch-size 32 --learning-rate 0.001 --seed 42 --split-seed 42 --output-dir results/nouveau_cnn_profond
```

`train.py` construit la même architecture, mais ne reproduit pas exactement le run historique : sa validation utilise `seed + 200` au lieu de 1234, ses options cuDNN diffèrent et il ne reprend pas Adam.

Le run original utilisait `train_depth.py --cnn` dans l’archive Colab fournie séparément. `config.json` conserve le commit de base et `training_code_sha256`, et `run_manifest.json` conserve le SHA-256 de l’archive source : `b9d1bba6a6c6155acb7006efe6d038c4b0504b0d747fecd0184b338cdaa816d5`. Les contrôles de reprise et les configurations sauvegardées n’ont pas été modifiés. `last.pt` conserve l’état de reprise, à utiliser uniquement avec les sources et l’environnement originaux concordants.
