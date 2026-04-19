import copy, itertools, time
import torch
import pandas as pd

from src.config import (
    DATASETS, MODELS, COMMON_HP, MODEL_HP, TUNING_GRID,
)
from src.data.loader import load_dataset
from src.utils import get_model, track_gpu_memory
from src.train import train_model
from src.evaluate import (
    evaluate,
    generate_performance_plots,
    plot_learning_curves,
    plot_lpe_vs_nolpe_bars,
    plot_lpe_vs_nolpe_tsne,
    plot_tuning_heatmap,
)


def _make_optimizer(model, model_name, overrides=None):
    base = MODEL_HP.get(model_name, MODEL_HP['GraphTransformer']).copy()
    if overrides:
        base.update(overrides)
    return torch.optim.AdamW(
        model.parameters(),
        lr=base['learning_rate'],
        weight_decay=base['weight_decay'],
    )


def _run(model_name, num_features, num_classes, data, device, hp_override=None):
    """
    Returns (model, acc, f1, nmi, train_losses, val_losses, best_epoch, elapsed).
    hp_override is merged into COMMON_HP for model construction.
    """
    model = get_model(model_name, num_features, num_classes, hp=hp_override).to(device)
    opt   = _make_optimizer(model, model_name, overrides=hp_override)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    epochs   = (hp_override or {}).get('epochs', COMMON_HP['epochs'])
    patience = COMMON_HP['early_stopping_patience']

    t0 = time.time()
    train_losses, val_losses, best_epoch = train_model(
        model, data, opt,
        epochs       = epochs,
        patience     = patience,
        record_every = max(1, epochs // 100),
    )
    elapsed = time.time() - t0

    acc, f1, nmi = evaluate(model, data)
    return model, acc, f1, nmi, train_losses, val_losses, best_epoch, elapsed



def tune_transformer(num_features, num_classes, data, device, dataset_name):
    """
    Tries all combinations in TUNING_GRID['GraphTransformer'].
    Returns (best_hp_dict, tuning_records_list).
    """
    grid    = TUNING_GRID['GraphTransformer']
    keys    = list(grid.keys())
    combos  = list(itertools.product(*[grid[k] for k in keys]))
    best_acc, best_hp, records = -1.0, {}, []

    print(f'\n  [Grid search — GraphTransformer on {dataset_name}]'
          f'  {len(combos)} configs …')

    for combo in combos:
        candidate = dict(zip(keys, combo))
        hp = {**candidate, 'epochs': 500, 'early_stopping_patience': 50}

        model = get_model('GraphTransformer', num_features, num_classes, hp=hp).to(device)
        opt   = torch.optim.AdamW(
            model.parameters(),
            lr=candidate['learning_rate'],
            weight_decay=MODEL_HP['GraphTransformer']['weight_decay'],
        )
        train_model(model, data, opt, epochs=500, patience=50, record_every=500)
        acc, _, nmi = evaluate(model, data)

        records.append({
            'lr': candidate['learning_rate'],
            'dropout': candidate['dropout'],
            'hidden_dim': candidate['hidden_dim'],
            'Accuracy': acc,
            'NMI': nmi,
        })
        print(f'    lr={candidate["learning_rate"]:.0e}  '
              f'do={candidate["dropout"]}  '
              f'hidden={candidate["hidden_dim"]}  '
              f'→ acc={acc:.4f}')

        if acc > best_acc:
            best_acc = acc
            best_hp  = candidate

    print(f'  ✓ Best: {best_hp}  (acc={best_acc:.4f})')
    return best_hp, records



def main():
    device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}\n{"="*55}')

    results       = []
    lpe_results   = {}   
    nolpe_results = {}
    trained_lpe   = {}   
    trained_nolpe = {}
    data_cache    = {}   

    for dataset_name in DATASETS:
        print(f'\n{"="*55}\nDataset: {dataset_name}\n{"="*55}')
        _, data = load_dataset(dataset_name, COMMON_HP['k_eigenvectors'])
        data    = data.to(device)
        data_cache[dataset_name] = data

        num_features = data.x.size(1) if data.x is not None else 1
        num_classes  = int(data.y.max().item()) + 1

        best_gt_hp, tuning_records = tune_transformer(
            num_features, num_classes, data, device, dataset_name
        )
        plot_tuning_heatmap(tuning_records, dataset_name, metric='Accuracy')

        for model_name in MODELS:
            print(f'\n  ── {model_name}')

            hp_override = copy.deepcopy(MODEL_HP[model_name])
            if model_name == 'GraphTransformer':
                hp_override.update(best_gt_hp)

            model, acc, f1, nmi, t_losses, v_losses, best_ep, elapsed = _run(
                model_name, num_features, num_classes, data, device,
                hp_override=hp_override,
            )
            avg_epoch_t = elapsed / COMMON_HP['epochs']
            peak_mem    = track_gpu_memory()

            print(f'     acc={acc:.4f}  f1={f1:.4f}  nmi={nmi:.4f}  '
                  f'best_epoch={best_ep}')

            generate_performance_plots(model, data, dataset_name, model_name)
            plot_learning_curves(t_losses, v_losses,
                                 dataset_name, model_name, best_ep,
                                 record_every=max(1, COMMON_HP['epochs'] // 100))

            results.append({
                'Dataset':           dataset_name,
                'Model':             model_name,
                'Accuracy':          round(acc, 4),
                'Macro_F1':          round(f1,  4),
                'NMI':               round(nmi, 4),
                'Best_Epoch':        best_ep,
                'Time/Epoch (s)':    round(avg_epoch_t, 5),
                'Peak GPU Mem (MB)': round(peak_mem, 1),
                'lr_used':           hp_override.get('learning_rate', ''),
                'dropout_used':      hp_override.get('dropout', ''),
                'hidden_used':       hp_override.get('hidden_dim', COMMON_HP['hidden_dim']),
            })

            if model_name == 'GraphTransformer':
                trained_lpe[dataset_name] = model
                lpe_results[dataset_name] = {
                    'Accuracy': acc, 'Macro_F1': f1, 'NMI': nmi,
                }

    print(f'\n{"="*55}\nLPE Ablation — all datasets\n{"="*55}')

    for dataset_name in DATASETS:
        data         = data_cache[dataset_name]
        num_features = data.x.size(1) if data.x is not None else 1
        num_classes  = int(data.y.max().item()) + 1

        print(f'\n  No-LPE run on {dataset_name} …')
        hp_nolpe = copy.deepcopy(MODEL_HP['GraphTransformerNoLPE'])

        model_nolpe, acc2, f12, nmi2, tl2, vl2, be2, _ = _run(
            'GraphTransformerNoLPE', num_features, num_classes, data, device,
            hp_override=hp_nolpe,
        )
        print(f'     No-LPE → acc={acc2:.4f}  f1={f12:.4f}  nmi={nmi2:.4f}  '
              f'best_epoch={be2}')

        plot_learning_curves(tl2, vl2, dataset_name, 'GraphTransformerNoLPE',
                             be2, record_every=max(1, COMMON_HP['epochs'] // 100))

        nolpe_results[dataset_name] = {
            'Accuracy': round(acc2, 4),
            'Macro_F1': round(f12,  4),
            'NMI':      round(nmi2, 4),
        }
        trained_nolpe[dataset_name] = model_nolpe

        plot_lpe_vs_nolpe_tsne(
            trained_lpe[dataset_name],
            model_nolpe,
            data,
            dataset_name,
        )

    plot_lpe_vs_nolpe_bars(lpe_results, nolpe_results, DATASETS)

    df = pd.DataFrame(results)
    df.to_csv('results.csv', index=False)
    print(f'\n{"="*55}\nFINAL RESULTS\n{"="*55}')
    print(df[['Dataset', 'Model', 'Accuracy', 'Macro_F1', 'NMI',
              'Best_Epoch', 'lr_used', 'dropout_used']].to_string(index=False))
    print('\nSaved → results.csv')
    print('Plots → results/plots/  |  results/ablation/  |  results/curves/')


if __name__ == '__main__':
    main()