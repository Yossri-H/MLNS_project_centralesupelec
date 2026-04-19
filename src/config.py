
DATASETS       = ["Cora", "CiteSeer", "Ego-Facebook"]
GRAPH_DATASETS = []

MODELS            = ["GCN", "GAT", "GraphTransformer"]
REGRESSION_MODELS = []

COMMON_HP = {
    "epochs":                   1500,
    "k_eigenvectors":           16,
    "hidden_dim":               128,   
    "num_layers":               2,
    "num_heads":                4,
    "early_stopping_patience":  100,   
}


MODEL_HP = {
    "GCN": {
        "learning_rate": 1e-3,
        "weight_decay":  5e-4,
        "dropout":       0.5,
    },
    "GAT": {
        "learning_rate": 5e-3,
        "weight_decay":  5e-4,
        "dropout":       0.6,
    },
    "GraphTransformer": {
        "learning_rate": 5e-4,   
        "weight_decay":  1e-4,   
        "dropout":       0.3,    
    },
    "GraphTransformerNoLPE": {
        "learning_rate": 5e-4,
        "weight_decay":  1e-4,
        "dropout":       0.3,
    },
}

TUNING_GRID = {
    "GraphTransformer": {
        "learning_rate": [1e-3, 5e-4, 1e-4],
        "weight_decay":  [1e-4, 5e-4],
        "dropout":       [0.3, 0.5],
        "hidden_dim":    [128, 256],
    }
}

HYPERPARAMETERS = {
    **COMMON_HP,
    "learning_rate": MODEL_HP["GraphTransformer"]["learning_rate"],
    "weight_decay":  MODEL_HP["GraphTransformer"]["weight_decay"],
}
