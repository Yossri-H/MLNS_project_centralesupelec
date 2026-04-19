import torch
import torch.nn.functional as F


def _forward(model, data, augment_lpe=False):
    is_transformer = 'Transformer' in model.__class__.__name__
    if is_transformer and hasattr(data, 'lpe'):
        lpe = data.lpe
        if augment_lpe:
            flip = torch.randint(0, 2, (1, lpe.size(1)), device=lpe.device) * 2 - 1
            lpe  = lpe * flip
        return model(data.x, data.edge_index, lpe)
    return model(data.x, data.edge_index)


def train_epoch(model, data, optimizer):
    model.train()
    optimizer.zero_grad()
    out  = _forward(model, data, augment_lpe=True)
    loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def _val_loss(model, data):
    model.eval()
    out = _forward(model, data, augment_lpe=False)
    return F.nll_loss(out[data.val_mask], data.y[data.val_mask]).item()


def train_model(model, data, optimizer, epochs, patience=100, record_every=10):
    
    best_val    = float('inf')
    best_state  = None
    no_improve  = 0
    best_epoch  = 0
    train_losses, val_losses = [], []

    for epoch in range(1, epochs + 1):
        t_loss = train_epoch(model, data, optimizer)
        v_loss = _val_loss(model, data)

        # Record for learning curves
        if epoch % record_every == 0 or epoch == 1:
            train_losses.append(t_loss)
            val_losses.append(v_loss)

        # Early stopping
        if v_loss < best_val - 1e-6:
            best_val   = v_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
            best_epoch = epoch
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)  

    return train_losses, val_losses, best_epoch


def train_epoch_regression(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        if hasattr(data, 'lpe') and 'Transformer' in model.__class__.__name__:
            flip = torch.randint(0, 2, (1, data.lpe.size(1)), device=device) * 2 - 1
            out  = model(data.x, data.edge_index, data.lpe * flip, data.batch)
        else:
            out  = model(data.x, data.edge_index, data.batch)
        loss = F.l1_loss(out, data.y.float())
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.num_graphs
    return total_loss / len(loader.dataset)