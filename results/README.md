# Résultats disponibles

| Dossier | Expérience |
| --- | --- |
| `comparison_test_50_epoques/` | Bilan final : CNN affine, CNN profond et U-Net, tous entraînés 50 époques et évalués sur les 10 000 images du test officiel |
| `reference/` | Premiers CNN baseline, additif et affine à 5 époques |
| `20_epoques/` | Comparaison des trois CNN à 20 époques, FID validation sur 1 000 images |
| `50_epoques/` | Comparaison des trois CNN à 50 époques, FID validation sur 1 000 images |
| `unet_5_epoques/` | CNN affine et U-Net affine à 5 époques, FID validation sur 1 000 images |
| `unet_50_epoques/` | U-Net affine à 50 époques et évaluation sur les 10 000 images du test officiel |
| `cnn_deep/` | CNN à 27 blocs : entraînement complet, poids, évaluation test, générations et comparaison historique |
| `euler_evaluation/` | Étude de 10 à 120 pas sur un CNN affine à 64 canaux, FID validation sur 1 000 images |

Dans les dossiers d’entraînement, `config.json` décrit le modèle et les
hyperparamètres, `loss.csv` les courbes et durées, `metrics.json` la synthèse.
`best.pt` est sélectionné sur la validation, `last.pt` conserve la dernière
époque. Les dossiers `evaluation*` contiennent les métriques et leur protocole.
Les dossiers `comparison/` rassemblent tableaux et figures.

Les valeurs de validation et de test sont séparées dans le README principal.
Le tableau historique du CNN profond compare des budgets de 50 / 50 / 5
époques ; le dossier `comparison_test_50_epoques/` compare les trois modèles
avec le même budget d’époques. Les évaluations test des références sont rangées
avec leurs modèles dans `50_epoques/affine/` et `unet_5_epoques/unet_affine/`.

Le run complet du CNN profond est dans `cnn_deep/cnn_B27_seed42/` : poids,
configuration, historique des pertes, métriques, reconstructions et générations.
Les fichiers importés du ZIP Colab sont conservés sans réécriture ; leurs chemins
absolus indiquent l’emplacement original. Les SHA-256 permettent de relier les
évaluations aux checkpoints malgré leur déplacement.

Le checkpoint à 64 canaux de l’étude Euler n’est pas inclus. Les mesures et
figures de cette étude restent disponibles.
