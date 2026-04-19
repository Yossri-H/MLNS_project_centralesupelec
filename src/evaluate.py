import os
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import f1_score, normalized_mutual_info_score, confusion_matrix
from sklearn.manifold import TSNE

os.makedirs('results/plots',    exist_ok=True)
os.makedirs('results/curves',   exist_ok=True)
os.makedirs('results/ablation', exist_ok=True)

_C = {
    'with_lpe':    '#2E86AB',
    'without_lpe': '#E84855',
    'train':       '#457B9D',
    'val':         '#E63946',
}


@torch.no_grad()
def get_predictions(model, data):
    model.eval()
    if hasattr(data, 'lpe') and 'Transformer' in model.__class__.__name__:
        out = model(data.x, data.edge_index, data.lpe)
    else:
        out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)
    return out, pred


@torch.no_grad()
def evaluate(model, data):
    out, pred = get_predictions(model, data)
    y_true    = data.y[data.test_mask].cpu().numpy()
    y_pred    = pred[data.test_mask].cpu().numpy()
    acc       = (y_pred == y_true).mean()
    macro_f1  = f1_score(y_true, y_pred, average='macro', zero_division=0)
    nmi       = normalized_mutual_info_score(y_true, y_pred)
    return acc, macro_f1, nmi


def plot_confusion_matrix(y_true, y_pred, dataset_name, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f'Confusion Matrix - {model_name} on {dataset_name}')
    plt.xlabel('Predicted Community')
    plt.ylabel('True Community')
    plt.tight_layout()
    plt.savefig(f'results/plots/{dataset_name}_{model_name}_confusion_matrix.png', dpi=300)
    plt.close()


def plot_tsne_embeddings(embeddings, labels, dataset_name, model_name):
    if embeddings.shape[1] < 2:
        return
    tsne   = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
    emb_2d = tsne.fit_transform(embeddings)
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(emb_2d[:, 0], emb_2d[:, 1],
                          c=labels, cmap='tab10', alpha=0.7, s=20)
    plt.legend(*scatter.legend_elements(), title="Communities",
               bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.title(f't-SNE Node Embeddings - {model_name} on {dataset_name}')
    plt.tight_layout()
    plt.savefig(f'results/plots/{dataset_name}_{model_name}_tsne.png', dpi=300)
    plt.close()


def generate_performance_plots(model, data, dataset_name, model_name):
    out, pred = get_predictions(model, data)
    plot_tsne_embeddings(out.cpu().numpy(), data.y.cpu().numpy(),
                         dataset_name, model_name)
    plot_confusion_matrix(data.y[data.test_mask].cpu().numpy(),
                          pred[data.test_mask].cpu().numpy(),
                          dataset_name, model_name)



def plot_learning_curves(train_losses, val_losses, dataset_name, model_name,
                         best_epoch=None, record_every=10):
   
    n      = len(train_losses)
    epochs = [i * record_every for i in range(1, n + 1)]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, train_losses, color=_C['train'], linewidth=1.8, label='Train loss')
    ax.plot(epochs, val_losses,   color=_C['val'],   linewidth=1.8,
            linestyle='--', label='Val loss')
    if best_epoch:
        ax.axvline(best_epoch, color='grey', linestyle=':', linewidth=1.2,
                   label=f'Best epoch ({best_epoch})')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('NLL Loss')
    ax.set_title(f'Learning Curves — {model_name} on {dataset_name}')
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    path = f'results/curves/{dataset_name}_{model_name}_learning_curve.png'
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'  Saved learning curve → {path}')



def plot_lpe_vs_nolpe_bars(lpe_results, nolpe_results, datasets):
    
    metrics = ['Accuracy', 'Macro_F1', 'NMI']
    x       = np.arange(len(metrics))
    width   = 0.35
    n_ds    = len(datasets)

    fig, axes = plt.subplots(1, n_ds, figsize=(5 * n_ds, 5), sharey=True)
    if n_ds == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        vals_lpe   = [lpe_results.get(ds,   {}).get(m, 0) for m in metrics]
        vals_nolpe = [nolpe_results.get(ds, {}).get(m, 0) for m in metrics]

        b1 = ax.bar(x - width / 2, vals_lpe,   width, label='With LPE',
                    color=_C['with_lpe'],    alpha=0.85)
        b2 = ax.bar(x + width / 2, vals_nolpe, width, label='Without LPE',
                    color=_C['without_lpe'], alpha=0.85)

        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                    f'{h:.3f}', ha='center', va='bottom', fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=10)
        ax.set_ylim(0, 1.15)
        ax.set_title(ds, fontsize=12, fontweight='bold')
        ax.set_ylabel('Score' if ax is axes[0] else '')
        ax.legend(fontsize=9)
        ax.grid(axis='y', alpha=0.25)

    fig.suptitle(
        'LPE Ablation — GraphTransformer: With vs. Without Laplacian Positional Encodings',
        fontsize=12, fontweight='bold', y=1.02,
    )
    fig.tight_layout()
    path = 'results/ablation/LPE_vs_NoLPE_bars.png'
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved LPE bar chart → {path}')


def plot_lpe_vs_nolpe_tsne(model_lpe, model_nolpe, data, dataset_name):
   
    @torch.no_grad()
    def _embed(m):
        out, _ = get_predictions(m, data)
        return out.cpu().numpy()

    emb_lpe   = _embed(model_lpe)
    emb_nolpe = _embed(model_nolpe)
    labels    = data.y.cpu().numpy()

    # Joint TSNE fit
    all_emb = np.vstack([emb_lpe, emb_nolpe])
    all_2d  = TSNE(n_components=2, random_state=42,
                   init='pca', learning_rate='auto').fit_transform(all_emb)
    n          = len(emb_lpe)
    lpe_2d     = all_2d[:n]
    nolpe_2d   = all_2d[n:]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, emb_2d, title in zip(
        axes,
        [lpe_2d, nolpe_2d],
        ['GraphTransformer  WITH  LPE', 'GraphTransformer  WITHOUT  LPE'],
    ):
        sc = ax.scatter(emb_2d[:, 0], emb_2d[:, 1],
                        c=labels, cmap='tab10', alpha=0.7, s=18)
        ax.legend(*sc.legend_elements(), title='Community',
                  bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f't-SNE Comparison — {dataset_name}', fontsize=13, y=1.01)
    fig.tight_layout()
    path = f'results/ablation/{dataset_name}_LPE_vs_NoLPE_tsne.png'
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved LPE t-SNE comparison → {path}')



def plot_tuning_heatmap(tuning_records, dataset_name, metric='Accuracy'):
  
    import pandas as pd
    df = pd.DataFrame(tuning_records)
    if df.empty or metric not in df.columns:
        return

    pivot = df.groupby(['lr', 'dropout'])[metric].max().unstack('dropout')
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='YlGn', ax=ax,
                linewidths=0.5, linecolor='white')
    ax.set_title(f'HP Tuning ({metric}) — GraphTransformer on {dataset_name}',
                 fontsize=10, fontweight='bold')
    ax.set_xlabel('Dropout')
    ax.set_ylabel('Learning Rate')
    fig.tight_layout()
    path = f'results/ablation/{dataset_name}_tuning_heatmap.png'
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'  Saved tuning heatmap → {path}')