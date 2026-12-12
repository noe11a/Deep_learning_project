"""Tableaux détaillés, écarts appariés et IC bootstrap de reconstruction."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--evaluation-name', default='evaluation_test')
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--allow-different-epochs', action='store_true',
                   help='Comparaison descriptive de poids historiques avec des budgets différents.')
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries, classes, paired, records = [], [], [], []
    for run in args.runs:
        cfg = json.loads((run/'config.json').read_text())
        tr = json.loads((run/'metrics.json').read_text())
        ev = json.loads((run/args.evaluation_name/'metrics.json').read_text())
        if any(c['variant'] == cfg['variant'] and c['seed'] == cfg['seed'] for _, c, _, _ in records):
            raise ValueError('Même variante et même seed répétées : pas deux entraînements indépendants.')
        if records and cfg['epochs'] != records[0][1]['epochs']:
            if not args.allow_different_epochs:
                raise ValueError('Budgets en époques différents.')
            print(f"Attention : comparaison descriptive, {run} entraîné {cfg['epochs']} époques.")
        if ev.get('checkpoint_sha256') != hashlib.sha256((run/'best.pt').read_bytes()).hexdigest():
            raise ValueError(f'Checkpoint modifié ou évaluation non vérifiable : {run}')
        arrays = dict(np.load(run/args.evaluation_name/'per_image.npz'))
        if records and ev['protocol'] != records[0][2]['protocol']:
            raise ValueError('Protocoles différents')
        records.append((run, cfg, ev, arrays))
        row = dict(run=str(run), variant=cfg['variant'], seed=cfg['seed'], epochs=cfg['epochs'], **tr,
                   edm_mse=ev['edm_mse'], fid=ev['fid'])
        for v in ev['denoising']:
            row[f"mse_{v['sigma']}"] = v['mse']
            row[f"psnr_{v['sigma']}"] = v['psnr_db']
        summaries.append(row)
        for key, values in arrays.items():
            if not key.startswith('mse_'):
                continue
            for label in range(10):
                a = values[arrays['labels'] == label]
                if len(a):
                    classes.append(dict(run=str(run), sigma=key[4:], label=label, n=len(a),
                        class_name=['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                                    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'][label],
                        mse=a.mean(), psnr_global_db=10*np.log10(4/a.mean())))
    # Toutes les paires, avec même seed de formation et mêmes images/bruits.
    for index, (run, cfg, ev, arrays) in enumerate(records):
        for ref in records[:index]:
            if ref[1]['seed'] != cfg['seed']:
                continue
            if not np.array_equal(arrays['labels'], ref[3]['labels']):
                raise ValueError('Ordre des images incompatible')
            for key, values in arrays.items():
                if not key.startswith('mse_'):
                    continue
                delta = values - ref[3][key]
                rng = np.random.default_rng(2026)
                boot = np.array([delta[rng.integers(len(delta), size=len(delta))].mean()
                                 for _ in range(1000)])
                paired.append(dict(reference=str(ref[0]), run=str(run), seed=cfg['seed'], sigma=key[4:],
                    delta_mse=delta.mean(), ci95_low=np.quantile(boot,.025), ci95_high=np.quantile(boot,.975),
                    mse_reduction_percent=100*(1-values.mean()/ref[3][key].mean()),
                    fraction_images_improved=float((delta<0).mean())))
    aggregate = []
    for variant in sorted(set(r['variant'] for r in summaries)):
        group = [r for r in summaries if r['variant']==variant]
        for metric in ['fid','edm_mse','best_valid_loss']:
            values = np.array([r[metric] for r in group if r[metric] is not None])
            if len(values):
                aggregate.append(dict(variant=variant, metric=metric, n_seeds=len(values),
                    mean=values.mean(), sample_std=values.std(ddof=1) if len(values)>1 else None))
    write_csv(args.output_dir/'summary.csv', summaries)
    write_csv(args.output_dir/'by_class.csv', classes)
    write_csv(args.output_dir/'paired_reconstruction.csv', paired)
    write_csv(args.output_dir/'across_training_seeds.csv', aggregate)
    (args.output_dir/'interpretation.txt').write_text(
        'Delta MSE < 0 : avantage au modèle comparé. IC bootstrap 95% conditionnel aux poids fixes, '
        'sur images de test appariées; ne mesure pas la variabilité due à entraînement. '
        'PSNR calculé à partir de la MSE globale, plage 2. Comparaisons multiples exploratoires. '
        'Moyenne et écart-type entre seeds de formation dans across_training_seeds.csv. '
        'Le FID est une estimation par seed : aucun IC FID calculé ici. '
        'Ne pas comparer les FID validation historiques aux FID test. '
        'Avec une seule seed, aucune conclusion sur la robustesse inter-entraînements.', encoding='utf-8')
    print(args.output_dir)


if __name__ == '__main__':
    main()
