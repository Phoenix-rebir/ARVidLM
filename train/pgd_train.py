# train/pgd_train.py
import torch
import torch.nn.functional as F

def l2_norm_pgd(x, keepdim=False): # Local L2 norm for PGD
    z = (x ** 2).view(x.shape[0], -1).sum(-1).sqrt()
    if keepdim:
        z_shape = [-1] + [1] * (len(x.shape) - 1)
        z = z.view(z_shape)
    return z

def pgd(
    forward,      # Callable model (e.g., ClipVisionModel instance)
    loss_fn,      # Callable loss function (e.g., ComputeLossWrapper instance)
    data_clean,   # Unnormalized clean image data
    targets,      # Ground truth (e.g., class labels or reference embeddings for L2)
    norm,         # 'linf' or 'l2' for perturbation norm
    eps,          # Epsilon for perturbation magnitude (already scaled to 0-1 range)
    iterations,   # Number of PGD iterations
    stepsize,     # Step size for PGD updates (already scaled to 0-1 range)
    output_normalize, # Bool: whether model's output embedding should be normalized by `forward` before loss_fn
    perturbation=None, # Optional initial perturbation
    mode='max',        # 'max' to maximize loss (adversarial attack)
    verbose=False
):
    """
    Projected Gradient Descent (PGD) attack.
    The `forward` function is the model that takes unnormalized image data.
    The `loss_fn` takes the output of `forward` and targets, and its internal
    reduction was set to 'mean' when it was created for PGD in train_one_epoch.
    """
    device = data_clean.device
    data_clean_dev = data_clean.clone().detach()
    # Ensure targets are on the same device if they are tensors
    targets_dev = targets.clone().detach().to(device) if isinstance(targets, torch.Tensor) else targets

    if perturbation is None:
        perturbation = torch.zeros_like(data_clean_dev)
        if norm.lower() == 'linf':
            perturbation.uniform_(-eps, eps) # Random start within Linf ball
        # For L2, often starts with zero or small random Gaussian, then project if needed.
        # Here, starting with zeros for L2 if not provided, PGD will move it.
    else:
        perturbation = perturbation.clone().detach()
    
    perturbation = perturbation.to(device)

    for i in range(iterations):
        perturbation.requires_grad_(True)
        
        data_perturbed = data_clean_dev + perturbation
        data_perturbed.clamp_(0.0, 1.0) # Clamp to valid image range [0,1]

        # Model's forward pass. `output_normalize` here is for the embedding
        # before it goes into `loss_fn`.
        output_embeddings = forward(data_perturbed, output_normalize=output_normalize)
        
        # `loss_fn` (ComputeLossWrapper) should return a SCALAR loss because its
        # `reduction` argument was set to 'mean' when created for PGD.
        calculated_loss = loss_fn(output_embeddings, targets_dev)

        # This check should ideally not be needed if loss_fn guarantees scalar for 'mean' reduction.
        if calculated_loss.ndim > 0:
            if verbose or i==0: # Print warning only once or if verbose
                 print(f"PGD WARNING iter {i}: loss from loss_fn was not scalar (shape: {calculated_loss.shape}). Forcing .mean().")
            scalar_loss_objective = calculated_loss.mean()
        else:
            scalar_loss_objective = calculated_loss
            
        if mode == 'max':
            objective_for_grad = -scalar_loss_objective
        else:
            objective_for_grad = scalar_loss_objective
        
        if perturbation.grad is not None:
            perturbation.grad.zero_()
        
        objective_for_grad.backward() # Computes gradient w.r.t. perturbation
        
        if perturbation.grad is None:
            raise RuntimeError("PGD: Perturbation gradient is None after backward().")
            
        gradient_update = perturbation.grad.data
        
        with torch.no_grad():
            if norm.lower() == 'linf':
                perturbation.add_(stepsize * torch.sign(gradient_update))
                perturbation.clamp_(-eps, eps) # Project perturbation back to Linf ball
            elif norm.lower() == 'l2':
                grad_norm = torch.linalg.norm(gradient_update.view(gradient_update.shape[0], -1), dim=1)
                # Reshape grad_norm to be broadcastable for division (N, 1, 1, 1 for images)
                reshaped_grad_norm = grad_norm.view(-1, *[1]*(data_clean_dev.ndim -1))
                
                perturbation.add_(stepsize * gradient_update / (reshaped_grad_norm + 1e-12))
                
                perturbation_total_norm = l2_norm_pgd(perturbation, keepdim=True)
                factor = eps / (perturbation_total_norm + 1e-12)
                perturbation.mul_(torch.min(torch.ones_like(factor), factor))
            else:
                raise ValueError(f"PGD norm '{norm}' not supported.")
        
        perturbation = perturbation.detach() # Detach for the next iteration

        if verbose and (i % max(1, iterations // 5) == 0 or i == iterations - 1):
            print(f"PGD Iter {i+1}/{iterations}: Loss objective for grad: {objective_for_grad.item():.4f}")

    final_data_perturbed = (data_clean_dev + perturbation).clamp_(0.0, 1.0)
    return final_data_perturbed