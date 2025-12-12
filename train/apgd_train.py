# train/apgd_train.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random

def L1_norm(x, keepdim=False):
    z = x.abs().view(x.shape[0], -1).sum(-1)
    if keepdim: z = z.view(-1, *[1]*(len(x.shape) - 1))
    return z

def L2_norm(x, keepdim=False): # Note: OpenCLIP and other libraries might call this differently
    z = (x ** 2).view(x.shape[0], -1).sum(-1).sqrt()
    if keepdim:
        z_shape = [-1] + [1] * (len(x.shape) - 1) # Corrected reshape for keepdim
        z = z.view(z_shape)
    return z

# ... (L0_norm, L1_projection, dlr_loss, dlr_loss_targeted, check_oscillation - assuming these are correct as per your version)
# For check_oscillation, ensure loss_history_steps has the right shape and content.

def check_oscillation(loss_history_steps, current_iter_idx, window_size, k3=0.75):
    # loss_history_steps: shape [n_iter, batch_size]
    # current_iter_idx: current iteration index `i`
    # window_size: `k_window`
    if current_iter_idx < window_size -1 : # Need at least k_window points up to current_iter_idx
        return torch.zeros(loss_history_steps.shape[1], device=loss_history_steps.device).bool()

    oscillation_flags = torch.zeros(loss_history_steps.shape[1], device=loss_history_steps.device).bool()
    # Check for each sample in the batch
    for sample_idx in range(loss_history_steps.shape[1]):
        num_non_decreasing = 0
        # Window is from [current_iter_idx - window_size + 1, current_iter_idx]
        # Comparisons are between step j and j-1 within this window
        for j_in_window_idx in range(max(0, current_iter_idx - window_size + 1), current_iter_idx): # Iterate up to i-1
            if loss_history_steps[j_in_window_idx + 1, sample_idx] >= loss_history_steps[j_in_window_idx, sample_idx]:
                num_non_decreasing += 1
        if num_non_decreasing >= window_size * k3 : # If too many non-decreasing steps
            oscillation_flags[sample_idx] = True
            
    return oscillation_flags


def apgd_train(model, x_unnormalized, y_targets, norm, eps, n_iter=10, use_rs=False, loss_fn=None,
               verbose=False, is_train=True, initial_stepsize=None):
    # model.eval() should be called by the caller (train_one_epoch) before passing here

    norm_orig = norm # For potential L1/L0 specific logic not fully implemented here
    norm = norm.replace('linf', 'Linf').replace('l2', 'L2') # Standardize norm name
    device = x_unnormalized.device
    batch_size = x_unnormalized.shape[0]
    ndims = len(x_unnormalized.shape) - 1 # For reshaping step_size

    x_adv = x_unnormalized.clone().detach()
    # x_best will store the adversarial example that maximizes the loss for each sample
    x_best = x_unnormalized.clone().detach()

    # Store individual losses at each step for adaptive step size
    loss_steps = torch.zeros([n_iter, batch_size], device=device)

    # APGD parameters (based on original AutoAttack APGD-CE)
    if norm == 'Linf':
        rho = 0.75 # For check_oscillation (k3 in your version)
        alpha_step = 2. if initial_stepsize is None else initial_stepsize / eps
        # k_window check logic for Linf usually involves checking points n_iter/2.2, n_iter/2, ...
        # For simplicity, using a fixed window relative to n_iter or a simpler check
        check_points = [int(p * n_iter) for p in [0.22, 0.5, 0.75, 0.9]] # Example check points
        # More simply, a sliding window for oscillation check
        k_window = max(int(0.22 * n_iter), 1) if n_iter > 5 else n_iter // 2 + 1


    elif norm == 'L2':
        rho = 0.75
        alpha_step = 2. if initial_stepsize is None else initial_stepsize / eps
        k_window = max(int(0.22 * n_iter), 1) if n_iter > 5 else n_iter // 2 + 1
    else:
        raise ValueError(f"Norm '{norm}' not supported by this APGD implementation.")

    step_size = alpha_step * eps * torch.ones([batch_size, *[1] * ndims], device=device)
    
    # Initial loss and gradient calculation
    x_adv.requires_grad_()
    with torch.enable_grad():
        # model is ClipVisionModel, expects unnormalized input
        # output_normalize=True for APGD as it usually works with normalized embeddings for CE/DLR loss
        temp_embeddings_or_logits = model(x_adv, output_normalize=True)
        loss_indiv = loss_fn(temp_embeddings_or_logits, y_targets) # loss_fn is ComputeLossWrapper

        # --- THIS IS THE CRITICAL CHECK FROM YOUR ERROR ---
        if loss_indiv.ndim == 0 or loss_indiv.shape[0] != batch_size:
             raise RuntimeError(f"APGD ERROR: loss_fn returned a loss with shape {loss_indiv.shape} "
                                f"but per-sample loss (shape [{batch_size}]) is expected. "
                                f"Check loss_fn's reduction argument (should be 'none').")
        # --- END CRITICAL CHECK ---

        loss_batch_for_grad = loss_indiv.sum() # Summing per-sample losses to get a scalar for .grad()
                                          # APGD attack aims to maximize this sum.
    grad = torch.autograd.grad(loss_batch_for_grad, [x_adv])[0].detach()
    x_adv = x_adv.detach()

    loss_best_so_far = loss_indiv.detach().clone() # Store best per-sample losses found
    x_best = x_adv.clone() # x_best corresponds to inputs that achieved loss_best_so_far

    # For adaptive step size reduction
    # Stores whether step size was reduced for a sample in the *previous* check period
    # True if NOT reduced, False if reduced. Initialize to True.
    step_size_not_reduced_in_prev_window = torch.ones_like(loss_best_so_far, dtype=torch.bool)
    loss_at_last_step_size_check = loss_best_so_far.clone()
    adaptive_step_counter = 0 # Counts iterations since last step_size check/reduction

    x_adv_old = x_adv.clone() # For momentum calculation

    for i in range(n_iter):
        with torch.no_grad(): # All updates to x_adv are done without tracking gradients
            grad_momentum_term = x_adv - x_adv_old # x_t - x_{t-1}
            x_adv_old = x_adv.clone()

            if norm == 'Linf':
                # APGD uses a specific momentum update, slightly different from simple PGD momentum
                # x_t^P = x_t + alpha_t * sign(grad(x_t))
                # x_{t+1} = x_t^P * gamma + (x_t + (x_t^P - x_t) - (x_{t-1} + alpha_{t-1}*sign(grad(x_{t-1}))) ) * (1-gamma)
                # For simplicity, using a common momentum variant:
                momentum_factor = 0.75 # Common momentum factor for later steps
                if i == 0 : momentum_factor = 0.0 # No momentum on first step for some variants
                
                update_step = step_size * torch.sign(grad)
                x_adv_candidate = x_adv + update_step + momentum_factor * grad_momentum_term
                
                # Project back to Linf ball around original x_unnormalized
                delta = torch.clamp(x_adv_candidate - x_unnormalized, -eps, eps)
                x_adv = x_unnormalized + delta
                x_adv = torch.clamp(x_adv, 0.0, 1.0) # Clamp to valid image range

            elif norm == 'L2':
                grad_normalized = grad / (L2_norm(grad, keepdim=True) + 1e-12)
                x_adv_updated_no_momentum = x_adv + step_size * grad_normalized # x_t^P

                momentum_factor = 0.75 if i > 0 else 0.0
                x_adv_candidate = x_adv_updated_no_momentum + momentum_factor * grad_momentum_term
                
                delta = x_adv_candidate - x_unnormalized
                delta_norm = L2_norm(delta, keepdim=True)
                rescale_factor = eps / (delta_norm + 1e-12)
                delta_projected = delta * torch.min(torch.ones_like(rescale_factor), rescale_factor)
                x_adv = x_unnormalized + delta_projected
                x_adv = torch.clamp(x_adv, 0.0, 1.0)
            # L1 not implemented in this pass
        
        # Calculate loss and gradient for the next step
        x_adv.requires_grad_()
        with torch.enable_grad():
            temp_embeddings_or_logits_current = model(x_adv, output_normalize=True)
            loss_indiv_current = loss_fn(temp_embeddings_or_logits_current, y_targets)
            if loss_indiv_current.ndim == 0 or loss_indiv_current.shape[0] != batch_size: # Should be per-sample
                 raise RuntimeError(f"APGD ERROR iter {i}: loss_fn returned scalar or wrong shape {loss_indiv_current.shape}. Expected [{batch_size}]")
            loss_batch_current_for_grad = loss_indiv_current.sum() # Sum for backward pass

        if i < n_iter - 1: # No need for gradient on the very last iteration
            grad = torch.autograd.grad(loss_batch_current_for_grad, [x_adv])[0].detach()
        x_adv = x_adv.detach() # Detach for next update cycle

        # Update x_best (adversarial example that maximizes per-sample loss)
        improved_loss_mask = (loss_indiv_current.detach() > loss_best_so_far)
        loss_best_so_far[improved_loss_mask] = loss_indiv_current[improved_loss_mask].detach()
        x_best[improved_loss_mask] = x_adv[improved_loss_mask].clone() # Update x_best

        if verbose and (i % max(1, n_iter // 5) == 0 or i == n_iter - 1) :
            print(f"  APGD iter {i+1}/{n_iter}: Current Batch Loss Sum: {loss_batch_current_for_grad.item():.4f}, "
                  f"Best Batch Loss Sum So Far: {loss_best_so_far.sum().item():.4f}, "
                  f"Mean Step Size: {step_size.mean().item():.4f}")

        # Adaptive step size logic (from AutoAttack's APGD-CE)
        loss_steps[i] = loss_indiv_current.detach() # Record current per-sample losses
        adaptive_step_counter += 1

        # Check for step size reduction every k_window iterations
        # This logic is based on Croce & Hein's "Reliable Evaluation of Adversarial Robustness with an Ensemble of Attacks"
        # Condition 1: f(x_i) > f(x_{i-1}) (loss increased or stayed same)
        # Condition 2: Sum_{j=i-k+1 to i} Indicator(f(x_j) > f(x_{j-1})) <= rho * k
        # Simplified: check if loss has not improved much or oscillates
        if adaptive_step_counter >= k_window:
            if norm in ['Linf', 'L2']: # Similar check for Linf and L2 in AutoAttack APGD
                # Check oscillation based on a window of losses
                # This is a simplified check focusing on non-decreasing steps
                osc_flags_current_window = check_oscillation(loss_steps, i, k_window, k3=rho)
                
                # Reduce step if (oscillation detected for a sample) AND (step size was not reduced for that sample in the *previous* window check)
                reduce_now_mask = osc_flags_current_window & step_size_not_reduced_in_prev_window

                if reduce_now_mask.sum() > 0:
                    step_size[reduce_now_mask.squeeze()] /= 2.0 # Halve step size for these samples
                    x_adv[reduce_now_mask.squeeze()] = x_best[reduce_now_mask.squeeze()].clone() # Reset to best known for these samples
                    if verbose: print(f"    APGD iter {i+1}: Reduced step for {reduce_now_mask.sum().item()} samples. New mean step: {step_size.mean().item():.4f}")
                
                loss_at_last_step_size_check = loss_best_so_far.clone() # Update loss at last check
                step_size_not_reduced_in_prev_window = ~reduce_now_mask # Update for next window period
                adaptive_step_counter = 0 # Reset window counter
            # L1 has its own Adasp logic, not fully implemented here.
    
    # The final adversarial examples are those in x_best, which maximized the loss
    return x_best.detach()