# (2026-12-18) VERBATIM excerpts of vila-code/vila_stage1/utils.py (weight_init, get_optim_groups, soft_update) and vila_stage1/train_rgbd_1214.py (compute_gram_loss) for the DMC port.
import torch, torch.nn as nn, torch.nn.functional as F

def weight_init(m):
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
        nn.init.orthogonal_(m.weight.data)
        if hasattr(m.bias, "data"):
            m.bias.data.fill_(0.0)
def get_optim_groups(model, weight_decay):
    return [
        {"params": (p for p in model.parameters() if p.dim() < 2), "weight_decay": 0.0},
        {"params": (p for p in model.parameters() if p.dim() >= 2), "weight_decay": weight_decay},
    ]

def soft_update(target, source, tau=1e-3):
    for target_param, source_param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_((1 - tau) * target_param.data + tau * source_param.data)

def compute_gram_loss(X, Y):
    """
    Compute Gram matrix loss between latent and true action representations.
    
    Args:
        X: [batch_size, latent_dim] - latent action (will be L2 normalized)
        Y: [batch_size, seq_len * act_dim] - true action sequences

    Returns:
        MSE loss between normalized Gram matrices (lower is better)
    
    Gram matrix represents pairwise similarity between samples in a batch.
    By matching Gram matrices of latent and true action spaces, we align
    their global similarity structure without requiring kernel bandwidth tuning.
    """
    # Guard against small batches
    n = X.shape[0]
    if n <= 1:
        return torch.tensor(0.0, device=X.device, requires_grad=True)
    
    X_norm = F.normalize(X, p=2, dim=1)
    # Compute pairwise cosine distance: 1 - cosine_similarity
    cosine_sim_X = torch.matmul(X_norm, X_norm.T)  # [B, B] cosine similarity matrix
    G_X = 1 - cosine_sim_X  # Convert to cosine distance
    G_X = F.normalize(G_X, p=2, dim=1)  # L2 normalize each row
    Y_norm = F.normalize(Y, p=2, dim=1)
    cosine_sim_Y = torch.matmul(Y_norm, Y_norm.T)
    G_Y = 1 - cosine_sim_Y  # Convert to cosine distance
    G_Y = F.normalize(G_Y, p=2, dim=1)  # L2 normalize each row
    
    # MSE loss between the two Gram matrices
    loss = F.mse_loss(G_X, G_Y)
    
    return loss
