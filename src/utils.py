import torch
from src.models.baselines   import GCN, GAT, GCNRegression, GATRegression
from src.models.transformer import (
    GraphTransformer,
    GraphTransformerNoLPE,
    GraphTransformerRegression,
)
from src.config import COMMON_HP, MODEL_HP


def get_model(model_name, in_channels, out_channels, hp=None):
    
    cfg     = {**COMMON_HP}
    if hp:
        cfg.update(hp)

    hidden  = cfg.get('hidden_dim',      COMMON_HP['hidden_dim'])
    layers  = cfg.get('num_layers',      COMMON_HP['num_layers'])
    heads   = cfg.get('num_heads',       COMMON_HP['num_heads'])
    k_eig   = cfg.get('k_eigenvectors',  COMMON_HP['k_eigenvectors'])
    default_do = MODEL_HP.get(model_name, MODEL_HP['GraphTransformer'])['dropout']
    dropout = cfg.get('dropout', default_do)

    if model_name == 'GCN':
        return GCN(in_channels, hidden, out_channels, layers)

    elif model_name == 'GAT':
        return GAT(in_channels, hidden, out_channels, layers, heads)

    elif model_name == 'GraphTransformer':
        return GraphTransformer(in_channels, hidden, out_channels,
                                layers, heads, k_eig, dropout=dropout)

    elif model_name == 'GraphTransformerNoLPE':                       # NEW
        return GraphTransformerNoLPE(in_channels, hidden, out_channels,
                                     layers, heads, dropout=dropout)

    elif model_name == 'GCNRegression':
        return GCNRegression(in_channels, hidden, out_channels, layers)

    elif model_name == 'GATRegression':
        return GATRegression(in_channels, hidden, out_channels, layers, heads)

    elif model_name == 'GraphTransformerRegression':
        return GraphTransformerRegression(in_channels, hidden, out_channels,
                                          layers, heads, k_eig)

    else:
        raise ValueError(f"Unknown model: '{model_name}'")


def track_gpu_memory():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    return 0.0