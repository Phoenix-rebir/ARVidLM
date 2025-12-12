# /home/longma/RobustVLM-main/train/adversarial_training_clip.py
import sys
import os
# --- MODIFICATION: Adjusted project_root logic slightly for clarity ---
# os.environ['CUDA_VISIBLE_DEVICES'] = "6"
project_root_train = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root_train not in sys.path:
    sys.path.append(project_root_train)

from train.datasets import COCOFlickrDataset, ImageNetDataset
# --- MODIFICATION: Import get_text_embeddings ---
from CLIP_eval.eval_utils import load_clip_model, get_text_embeddings

# Assuming open_flamingo is a sibling directory to project_root or in PYTHONPATH
open_flamingo_path = os.path.join(project_root_train, "open_flamingo")
if os.path.exists(open_flamingo_path) and open_flamingo_path not in sys.path:
    sys.path.append(open_flamingo_path)
elif "open_flamingo" not in sys.path and os.path.abspath("open_flamingo") not in sys.path:
    if os.path.exists(os.path.abspath("open_flamingo")):
      sys.path.append(os.path.abspath("open_flamingo"))


import shutil
import time
import string
import random
import copy
import json # Added for saving args

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from training.scheduler import cosine_lr
from torchvision import transforms
from open_flamingo.eval.classification_utils import IMAGENET_1K_CLASS_ID_TO_LABEL


from train.pgd_train import pgd
from train.apgd_train import apgd_train as apgd # Assuming apgd_train is correctly defined in this file
import wandb
from train.utils import init_wandb, AverageMeter
from train.sam_data import SamData
from open_flamingo.eval.models.utils import unwrap_model
from train.utils import str2bool

import argparse

# --- Debug prints for environment at the very start ---
print("--- Python Environment for Training Script (Top of File) ---")
print(f"Python Executable: {sys.executable}")
print(f"Python Version: {sys.version}")
try:
    print(f"open_clip Path: {open_clip.__file__}")
    from importlib.metadata import version
    print(f"open_clip Version: {version('open-clip-torch')}")
except Exception as e:
    print(f"Could not get open_clip version or path: {e}")
print(f"Initial sys.path: {sys.path}")
print("----------------------------------------------------")


parser = argparse.ArgumentParser()
parser.add_argument('--clip_model_name', type=str, default="ViT-g-14", help='ViT-L/14, ViT-B-32, ViT-g-14, etc.')
parser.add_argument('--pretrained', type=str, default="/desay2PB/ct/dev/johntime/RobustVLM/extracted_ma_lmm_visual_parts.pth", help="Path to pretrained weights, or 'openai', or path to MA-LMM extracted visual parts")
parser.add_argument('--dataset', type=str, default='imagenet')
parser.add_argument('--template', type=str, default='std')
parser.add_argument('--imagenet_root', type=str, default='/desay2PB/ct/dev/johntime/', help='Imagenet dataset root directory') # Corrected your path in log
parser.add_argument('--output_normalize', type=str2bool, default=False, help='Whether the embedding is normalized for the finetuning model output')
parser.add_argument('--start_step', type=int, default=0, help='Start step for training')
parser.add_argument('--optimizer_state', type=str, default='', help='Optimizer state file path')
parser.add_argument('--steps', type=int, default=10000, help='Number of training steps')
parser.add_argument('--warmup', type=int, default=500, help='Warmup steps')
parser.add_argument('--batch_size', type=int, default=2) # Kept your batch_size=2 from log
parser.add_argument('--loss', type=str, default='l2', help='ce, l2')
parser.add_argument('--loss_clean', type=str, default='none', help='ce, l2')
parser.add_argument('--clean_weight', type=float, default=0., help='Weight for clean loss')
parser.add_argument('--trades', type=str2bool, default=False, help='Use TRADES')
parser.add_argument('--opt', type=str, default='adamw', help='Optimizer type; sgd, adamw')
parser.add_argument('--momentum_sgd', type=float, default=0.9, help='Momentum for SGD optimizer')
parser.add_argument('--lr', type=float, default=1e-6, help='Learning rate')
parser.add_argument('--wd', type=float, default=1e-4, help='Weight decay')
parser.add_argument('--attack', type=str, default='pgd', help='Adversarial attack type') # Changed from apgd to pgd from your log
parser.add_argument('--inner_loss', type=str, default='l2', help='Inner loss function for adversarial training') # Changed from ce to l2 from your log
parser.add_argument('--norm', type=str, default='linf', help='Norm for adversarial perturbation')
parser.add_argument('--eps', type=float, default=4, help='Epsilon for adversarial perturbation (e.g., 4/255)')
parser.add_argument('--iterations_adv', type=int, default=5, help='Iterations for adversarial attack')
parser.add_argument('--stepsize_adv', type=float, default=1, help='Step size for adversarial attack (e.g., 1/255 for pgd)') # Defaulted to 1 for pgd (will be scaled by eps/iters usually)
parser.add_argument('--wandb', type=str2bool, default=False, help='Use Weights & Biases for logging')
parser.add_argument('--experiment_name', type=str, default='MALMM') # From your log
parser.add_argument('--overwrite', type=str2bool, default=True, help='Overwrite existing directory')
parser.add_argument('--log_freq', type=int, default=100, help='Logging frequency')
parser.add_argument('--eval_freq', type=int, default=500, help='Evaluation frequency')
parser.add_argument('--output_dir', type=str, default="/output", help='Base output directory') # Base dir, full name constructed later
parser.add_argument('--save_checkpoints', type=str2bool, default=True, help='Save 10 training checkpoints')
parser.add_argument('--devices', type=str, default='0', help='Device IDs for CUDA, e.g., "0" or "0,1"')


class ClipVisionModel(torch.nn.Module):
    def __init__(self, model_visual_part, args, normalize_transform):
        super().__init__()
        self.model = model_visual_part
        self.args = args
        self.normalize = normalize_transform

    def forward(self, vision_input_unnormalized, output_normalize=None):
        should_normalize_output = self.args.output_normalize
        if output_normalize is not None: should_normalize_output = output_normalize
        normalized_vision_input = self.normalize(vision_input_unnormalized)
        embedding = self.model(normalized_vision_input)
        if should_normalize_output: embedding = F.normalize(embedding, dim=-1)
        return embedding

class ComputeLossWrapper:
    def __init__(self, embedding_orig_ref, embedding_text_labels_norm, reduction='mean', loss=None, logit_scale=100.):
        self.embedding_orig_ref = embedding_orig_ref
        self.embedding_text_labels_norm = embedding_text_labels_norm
        self.reduction = reduction
        self.loss_str = loss
        self.logit_scale = logit_scale
    def __call__(self, embedding_current_model, targets):
        return compute_loss(
            loss_str=self.loss_str, embedding=embedding_current_model, targets=targets,
            embedding_orig_ref=self.embedding_orig_ref, logit_scale=self.logit_scale,
            embedding_text_labels_norm=self.embedding_text_labels_norm, reduction=self.reduction
        )

def main(args):
    if args.wandb:
        init_wandb(project_name='clip-finetune-malmm', model_name=args.finetuned_model_name, config=vars(args))
    else:
        wandb.init(mode='disabled')
    print(f"Effective Arguments:\n{'-' * 20}")
    for arg_name, value in vars(args).items(): print(f"{arg_name}: {value}")
    print(f"{'-' * 20}")

    if args.overwrite and os.path.exists(args.output_dir) and args.output_dir != "/output": # Safety check for base /output
        print(f"Overwriting and removing existing output directory: {args.output_dir}")
        shutil.rmtree(args.output_dir)
    elif args.overwrite and args.output_dir == "/output":
         print(f"Warning: Overwrite is True, but output_dir is '/output'. Please specify a more precise output_dir to allow overwriting.")


    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'checkpoints'), exist_ok=True)
    with open(os.path.join(args.output_dir, 'args.json'), 'w') as f_args:
        json.dump(vars(args), f_args, indent=2)

    if args.devices: os.environ['CUDA_VISIBLE_DEVICES'] = args.devices
    num_gpus_available_pytorch = torch.cuda.device_count()
    main_device_torch = torch.device("cuda:0" if torch.cuda.is_available() and num_gpus_available_pytorch > 0 else "cpu")
    num_gpus_to_use_for_dp = len(args.devices.split(',')) if args.devices and torch.cuda.is_available() and num_gpus_available_pytorch > 0 else (num_gpus_available_pytorch if num_gpus_available_pytorch > 0 else 0)
    if num_gpus_to_use_for_dp == 0 and main_device_torch.type == 'cuda': num_gpus_to_use_for_dp = 1
    elif main_device_torch.type == 'cpu': num_gpus_to_use_for_dp = 0

    print(f"Using main_device for model parameters: {main_device_torch}")
    print(f"Number of GPUs PyTorch sees (after CUDA_VISIBLE_DEVICES): {num_gpus_available_pytorch}")
    print(f"Number of GPUs intended for DataParallel: {num_gpus_to_use_for_dp}")

    base_tag_for_text_tower = None
    try:
        tags_for_model = open_clip.list_pretrained_tags_by_model(args.clip_model_name)
        if tags_for_model:
            for tag in tags_for_model:
                if any(ds_name in tag.lower() for ds_name in ["laion2b", "laion", "yfcc", "datacomp"]): # Prioritize large web datasets
                    base_tag_for_text_tower = tag
                    break
            if not base_tag_for_text_tower: base_tag_for_text_tower = tags_for_model[0]
    except Exception as e_tags:
        print(f"Warning: Could not list pretrained tags for {args.clip_model_name}: {e_tags}")

    if not base_tag_for_text_tower and args.clip_model_name == "ViT-g-14": # Specific fallback for ViT-g-14
        base_tag_for_text_tower = "laion2b_s12b_b42k" # From your log
        print(f"Manually setting base_tag_for_text_tower to '{base_tag_for_text_tower}' for ViT-g-14.")


    if not base_tag_for_text_tower:
        print(f"WARNING: Could not automatically find a suitable pretrained tag for '{args.clip_model_name}' text tower.")
        print("Text embeddings might be random, leading to poor CE loss / accuracy if used.")
    else:
         print(f"Attempting to find pretrained tag for text tower for '{args.clip_model_name}'... Found: {base_tag_for_text_tower}")


    print(f"Loading model: arch='{args.clip_model_name}', visual_weights_path='{args.pretrained}', base_tag_for_text_tower='{base_tag_for_text_tower}'")
    model_full_clip, preprocessor_no_norm, normalize_transform = load_clip_model(
        clip_model_name=args.clip_model_name,
        pretrained=args.pretrained,
        base_model_pretrained_tag=base_tag_for_text_tower
    )
    model_full_clip.to(main_device_torch)
    print(f"Loaded full CLIP model structure '{args.clip_model_name}' and moved to {main_device_torch}")

    model_orig_visual_part = copy.deepcopy(model_full_clip.visual)
    model_orig_wrapped = ClipVisionModel(model_visual_part=model_orig_visual_part, args=args, normalize_transform=normalize_transform)
    model_orig_wrapped.to(main_device_torch)
    if num_gpus_to_use_for_dp > 1: model_orig_wrapped = torch.nn.DataParallel(model_orig_wrapped, device_ids=list(range(num_gpus_to_use_for_dp)))
    model_orig_wrapped.eval()
    print(f"Created model_orig_wrapped. Is DataParallel: {isinstance(model_orig_wrapped, torch.nn.DataParallel)}")

    model_to_finetune_wrapped = ClipVisionModel(model_visual_part=model_full_clip.visual, args=args, normalize_transform=normalize_transform)
    model_to_finetune_wrapped.to(main_device_torch)
    if num_gpus_to_use_for_dp > 1: model_to_finetune_wrapped = torch.nn.DataParallel(model_to_finetune_wrapped, device_ids=list(range(num_gpus_to_use_for_dp)))
    print(f"Created model_to_finetune_wrapped. Is DataParallel: {isinstance(model_to_finetune_wrapped, torch.nn.DataParallel)}")

    if args.dataset == 'imagenet':
        dataset_train_path = os.path.join(args.imagenet_root, 'train')
        dataset_val_path = os.path.join(args.imagenet_root, 'val')
        if not os.path.exists(dataset_train_path): raise FileNotFoundError(f"ImageNet train directory not found: {dataset_train_path}")
        if not os.path.exists(dataset_val_path): raise FileNotFoundError(f"ImageNet val directory not found: {dataset_val_path}")
        dataset_train = ImageNetDataset(root=dataset_train_path, transform=preprocessor_no_norm)
        dataset_eval = ImageNetDataset(root=dataset_val_path, transform=preprocessor_no_norm)
    else: raise ValueError(f"Dataset {args.dataset} not supported.")

    dataloader_train = DataLoader(dataset_train, batch_size=args.batch_size, shuffle=True, num_workers=8, drop_last=True, pin_memory=True)
    dataloader_eval = DataLoader(dataset_eval, batch_size=args.batch_size, shuffle=False, num_workers=8, drop_last=False, pin_memory=True)

    print(f"Generating text embeddings using text tower from '{args.clip_model_name}' (base tag: '{base_tag_for_text_tower}')...")
    embedding_text_labels_norm = get_text_embeddings(
         clip_model_with_text_encoder=model_full_clip,
         dataset_name_or_texts_list='imagenet' # Assuming ImageNet for now
    )
    embedding_text_labels_norm = embedding_text_labels_norm.to(main_device_torch)
    print(f"Generated text embeddings on {embedding_text_labels_norm.device}, shape: {embedding_text_labels_norm.shape}")

    params_to_optimize = unwrap_model(model_to_finetune_wrapped).model.parameters()
    if args.opt == 'adamw': optimizer = torch.optim.AdamW(params_to_optimize, lr=args.lr, weight_decay=args.wd)
    elif args.opt == 'sgd': optimizer = torch.optim.SGD(params_to_optimize, lr=args.lr, momentum=args.momentum_sgd, weight_decay=args.wd)
    else: raise ValueError(f"Optimizer {args.opt} not supported.") # Corrected args.optimizer to args.opt
    if args.optimizer_state and os.path.exists(args.optimizer_state):
        print(f"Loading optimizer state from: {args.optimizer_state}")
        optimizer.load_state_dict(torch.load(args.optimizer_state, map_location=main_device_torch,strict=False))#strict=False
    scheduler = cosine_lr(optimizer, args.lr, args.warmup, args.steps)
    total_epochs = args.steps / len(dataloader_train) if len(dataloader_train) > 0 else 0
    args.total_epochs = total_epochs
    print(f'Training for approximately {total_epochs:.2f} epochs ({args.steps} steps).')

    step_total = args.start_step
    current_epoch = 0
    while step_total < args.steps:
        print(f"Starting Epoch {current_epoch}, Current Step: {step_total}")
        step_total = train_one_epoch(
            step_total=step_total, model_being_trained=model_to_finetune_wrapped,
            model_orig_reference=model_orig_wrapped, dataloader_train=dataloader_train,
            dataloader_eval=dataloader_eval, optimizer=optimizer, scheduler=scheduler,
            embedding_text_labels_norm=embedding_text_labels_norm, args=args,
            current_epoch=current_epoch, main_device=main_device_torch
        )
        print(f'Epoch {current_epoch} done. Total steps: {step_total}')
        current_epoch += 1

    final_model_path = os.path.join(args.output_dir, 'checkpoints', 'final_visual_encoder.pt')
    final_opt_path = os.path.join(args.output_dir, 'checkpoints', 'final_opt.pt')
    torch.save(unwrap_model(model_to_finetune_wrapped).model.state_dict(), final_model_path)
    torch.save(optimizer.state_dict(), final_opt_path)
    print(f"Saved final finetuned visual encoder to {final_model_path} and optimizer state to {final_opt_path}")
    print("Training finished.")


def train_one_epoch(
        step_total, model_being_trained, model_orig_reference, dataloader_train, optimizer, scheduler,
        embedding_text_labels_norm, args, current_epoch, main_device, dataloader_eval=None
):
    model_orig_reference.eval()
    model_being_trained.train()

    loss_meter = AverageMeter('loss_adv')
    cos_sim_meter = AverageMeter('cos_sim_adv')
    if args.clean_weight > 0:
        loss_clean_meter = AverageMeter('loss_clean')
        cos_sim_clean_meter = AverageMeter('cos_sim_clean')
    acc_meter = AverageMeter('acc_clean')
    racc_meter = AverageMeter('acc_robust')

    epoch_start_time = time.time()
    # accumulation_steps = 4 # Example, adjust as needed or make it an arg
    # optimizer.zero_grad() # Zero out gradients before starting accumulation for an epoch

    for i, batch_data in enumerate(dataloader_train):
        if isinstance(batch_data, (list, tuple)) and len(batch_data) == 2:
            data_unnormalized, targets = batch_data; is_classification = True
        else:
            data_unnormalized = batch_data; targets = None; is_classification = False

        data_unnormalized = data_unnormalized.to(main_device)
        n_samples = data_unnormalized.shape[0]
        if is_classification and targets is not None: targets = targets.to(main_device)

        with torch.no_grad():
            embedding_orig_ref_batch = model_orig_reference(
                vision_input_unnormalized=data_unnormalized, output_normalize=args.output_normalize
            )
        
        current_model_logit_scale = 100. # Default
        unwrapped_finetuning_model_visual = unwrap_model(model_being_trained).model # This is VisionTransformer
        # To get logit_scale, we need the full CLIP model that contains this visual part
        # Assuming model_full_clip (from main) is accessible or its logit_scale is passed
        # For now, let's assume a default or find it on the full clip model if passed differently.
        # This needs to be resolved if CE loss relies on a learned logit_scale.
        # The `model_full_clip` is not directly available in `train_one_epoch`.
        # Best to pass `model_full_clip.logit_scale.exp().item()` if needed for CE loss.
        # For L2 loss, logit_scale is not used.
        
        # For simplicity, if CE loss is used, it will use the default 100.
        # If you finetune logit_scale, this part needs more careful handling.


        loss_inner_wrapper = ComputeLossWrapper(
            embedding_orig_ref=embedding_orig_ref_batch,
            embedding_text_labels_norm=embedding_text_labels_norm if args.inner_loss == 'ce' else None,
            reduction='none', # APGD/PGD usually want per-sample losses to find worst cases
            loss=args.inner_loss,
            logit_scale=current_model_logit_scale
        )
        model_being_trained.eval()

        if args.attack == 'pgd':
            output_normalize_for_pgd_loss = True if args.inner_loss == 'ce' else args.output_normalize
            data_adv_unnormalized = pgd(
                forward=model_being_trained, # Pass the callable model
                loss_fn=loss_inner_wrapper,
                data_clean=data_unnormalized,
                targets=targets, norm=args.norm, eps=args.eps,
                iterations=args.iterations_adv, stepsize=args.stepsize_adv,
                output_normalize=output_normalize_for_pgd_loss, # For loss_fn inside PGD
                perturbation=None, mode='max', verbose=False
            )
        elif args.attack == 'apgd':
             data_adv_unnormalized = apgd(
                model=model_being_trained, loss_fn=loss_inner_wrapper,
                x_unnormalized=data_unnormalized, y_targets=targets, # Using corrected param name
                norm=args.norm, eps=args.eps, n_iter=args.iterations_adv, verbose=False
            )
        elif args.attack == 'none': data_adv_unnormalized = data_unnormalized.clone()
        else: raise ValueError(f"Attack {args.attack} not supported.")
        
        del loss_inner_wrapper
        model_being_trained.train()

        embedding_clean = model_being_trained(data_unnormalized, output_normalize=args.output_normalize)
        loss_val_clean = torch.tensor(0., device=main_device)
        if args.clean_weight > 0.0:
            loss_val_clean = compute_loss(
                loss_str=args.loss_clean, embedding=embedding_clean,
                targets=targets if args.loss_clean == 'ce' else embedding_orig_ref_batch,
                embedding_orig_ref=embedding_orig_ref_batch, logit_scale=current_model_logit_scale,
                embedding_text_labels_norm=embedding_text_labels_norm if args.loss_clean == 'ce' else None,
                reduction='mean'
            )
            if args.clean_weight > 0: loss_clean_meter.update(loss_val_clean.item(), n_samples)

        embedding_adv = model_being_trained(data_adv_unnormalized, output_normalize=args.output_normalize)
        ref_for_adv_loss = embedding_orig_ref_batch
        if args.trades and args.loss == 'l2': ref_for_adv_loss = embedding_clean.detach()
        loss_val_adv = compute_loss(
            loss_str=args.loss, embedding=embedding_adv,
            targets=targets if args.loss == 'ce' else ref_for_adv_loss,
            embedding_orig_ref=ref_for_adv_loss, logit_scale=current_model_logit_scale,
            embedding_text_labels_norm=embedding_text_labels_norm if args.loss == 'ce' else None,
            reduction='mean'
        )
        loss_total = (1.0 - args.clean_weight) * loss_val_adv + args.clean_weight * loss_val_clean
        
        loss_total.backward() # No grad accumulation for now, can be added back
        optimizer.step()
        optimizer.zero_grad()
        
        step_total += 1
        scheduler(step_total) # Scheduler steps with global steps

        with torch.no_grad():
            cos_sim_adv_val = F.cosine_similarity(embedding_adv, embedding_orig_ref_batch, dim=1).mean()
            cos_sim_meter.update(cos_sim_adv_val.item(), n_samples)
            if args.clean_weight > 0:
                cos_sim_clean_val = F.cosine_similarity(embedding_clean, embedding_orig_ref_batch, dim=1).mean()
                cos_sim_clean_meter.update(cos_sim_clean_val.item(), n_samples)
            if is_classification and targets is not None:
                logits_adv = (F.normalize(embedding_adv, dim=-1) @ embedding_text_labels_norm) * current_model_logit_scale
                racc_val = compute_acc(logits_adv, targets)
                racc_meter.update(racc_val, n_samples)
                logits_clean = (F.normalize(embedding_clean, dim=-1) @ embedding_text_labels_norm) * current_model_logit_scale
                acc_val = compute_acc(logits_clean, targets)
                acc_meter.update(acc_val, n_samples)
            else: acc_val, racc_val = None, None
        loss_meter.update(loss_val_adv.item(), n_samples)

        eval_logs = {}
        if dataloader_eval and args.eval_freq > 0 and (step_total % args.eval_freq == 0):
            model_being_trained.eval()
            eval_data_unnormalized, eval_targets = next(iter(dataloader_eval)) # Potential StopIteration if eval_freq is too high for small dataset
            eval_data_unnormalized, eval_targets = eval_data_unnormalized.to(main_device), eval_targets.to(main_device)
            eval_loss_wrapper = ComputeLossWrapper(
                embedding_orig_ref=None, embedding_text_labels_norm=embedding_text_labels_norm,
                reduction='none', loss='ce', logit_scale=current_model_logit_scale
            )
            eval_data_adv_unnormalized = apgd(
                model=model_being_trained, loss_fn=eval_loss_wrapper, x_unnormalized=eval_data_unnormalized, y_targets=eval_targets,
                norm=args.norm, eps=args.eps, n_iter=20, verbose=False # Using args.eps (already scaled)
            )
            with torch.no_grad():
                eval_embedding_adv_norm = model_being_trained(eval_data_adv_unnormalized, output_normalize=True)
                eval_logits_adv = (eval_embedding_adv_norm @ embedding_text_labels_norm) * current_model_logit_scale
                eval_racc = compute_acc(eval_logits_adv, eval_targets)
                eval_embedding_clean_norm = model_being_trained(eval_data_unnormalized, output_normalize=True)
                eval_logits_clean = (eval_embedding_clean_norm @ embedding_text_labels_norm) * current_model_logit_scale
                eval_acc = compute_acc(eval_logits_clean, eval_targets)
                eval_cos_sim = F.cosine_similarity(eval_embedding_adv_norm, eval_embedding_clean_norm, dim=1).mean()
            eval_logs['eval/racc'] = eval_racc; eval_logs['eval/acc'] = eval_acc; eval_logs['eval/cos_sim'] = eval_cos_sim.item()
            print(f'[Eval @ step {step_total}] Acc: {eval_acc:.2f}% | Robust Acc: {eval_racc:.2f}% | CosSim (Adv/Clean): {eval_cos_sim.item():.3f}')
            model_being_trained.train()

        current_lr = optimizer.param_groups[0].get('lr')
        if step_total % args.log_freq == 0:
            # ... (logging logic, same as your version) ...
            log_str_list = [f"[Epoch {current_epoch} | Step {step_total}/{args.steps}]", f"LR: {current_lr:.2e}", f"LossAdv: {loss_val_adv.item():.4f} (avg: {loss_meter.avg:.4f})", f"CosSimAdv: {cos_sim_adv_val.item():.3f} (avg: {cos_sim_meter.avg:.3f})"]
            if args.clean_weight > 0: log_str_list.extend([f"LossClean: {loss_val_clean.item():.4f} (avg: {loss_clean_meter.avg:.4f})", f"CosSimClean: {cos_sim_clean_val.item():.3f} (avg: {cos_sim_clean_meter.avg:.3f})"])
            if is_classification and acc_val is not None: log_str_list.extend([f"AccClean: {acc_val:.2f}% (avg: {acc_meter.avg:.2f}%)", f"AccRobust: {racc_val:.2f}% (avg: {racc_meter.avg:.2f}%)"])
            print(" | ".join(log_str_list))
            log_data_wandb = {'train/step': step_total, 'train/epoch': current_epoch + i / len(dataloader_train), 'train/lr': current_lr, 'train/loss_adv': loss_val_adv.item(), 'train/loss_adv_avg': loss_meter.avg, 'train/cos_sim_adv': cos_sim_adv_val.item(), 'train/cos_sim_adv_avg': cos_sim_meter.avg}
            if args.clean_weight > 0: log_data_wandb.update({'train/loss_clean': loss_val_clean.item(), 'train/loss_clean_avg': loss_clean_meter.avg, 'train/cos_sim_clean': cos_sim_clean_val.item(), 'train/cos_sim_clean_avg': cos_sim_clean_meter.avg})
            if is_classification and acc_val is not None: log_data_wandb.update({'train/acc_clean': acc_val, 'train/acc_clean_avg': acc_meter.avg, 'train/acc_robust': racc_val, 'train/acc_robust_avg': racc_meter.avg})
            log_data_wandb.update(eval_logs)
            wandb.log(log_data_wandb)


        if args.save_checkpoints and args.steps > 0 and (step_total % (args.steps // 10 if args.steps >=10 else args.steps) == 0 or step_total == args.steps):
            if (args.steps // 10 == 0 and step_total != args.steps) : pass # Avoid saving too often for very short total steps
            else:
                ckpt_path = os.path.join(args.output_dir, 'checkpoints', f'step_{step_total}.pt'); opt_path = os.path.join(args.output_dir, 'checkpoints', f'step_{step_total}_opt.pt')
                torch.save(unwrap_model(model_being_trained).model.state_dict(), ckpt_path); torch.save(optimizer.state_dict(), opt_path)
                print(f"Saved checkpoint at step {step_total} to {ckpt_path}")
        if step_total % 200 == 0:
            fb_ckpt_path = os.path.join(args.output_dir, 'checkpoints', f'fallback_latest.pt'); fb_opt_path = os.path.join(args.output_dir, 'checkpoints', f'fallback_latest_opt.pt')
            torch.save(unwrap_model(model_being_trained).model.state_dict(), fb_ckpt_path); torch.save(optimizer.state_dict(), fb_opt_path)

        if step_total >= args.steps: break
        del embedding_orig_ref_batch, embedding_clean, embedding_adv, loss_val_adv, loss_total
        if args.clean_weight > 0: del loss_val_clean
        if 'data_unnormalized' in locals(): del data_unnormalized
        if 'data_adv_unnormalized' in locals(): del data_adv_unnormalized
        torch.cuda.empty_cache()
    return step_total

@torch.no_grad()
def compute_acc(logits, targets):
    if logits is None or targets is None: return 0.0
    preds = logits.max(dim=1)[1]
    acc = preds.eq(targets).sum().item() / targets.shape[0] * 100.0
    return acc

def compute_loss(loss_str, embedding, targets, embedding_orig_ref, logit_scale,
                 embedding_text_labels_norm=None, reduction='mean'):
    if loss_str.lower() == 'l2':
        loss = l2_loss(out=embedding, targets_or_ref_embedding=embedding_orig_ref, reduction=reduction)
    elif loss_str.lower() == 'ce':
        if embedding_text_labels_norm is None: raise ValueError("embedding_text_labels_norm required for CE loss.")
        logits = (embedding @ embedding_text_labels_norm) * logit_scale
        loss = ce_loss(out_logits=logits, class_targets=targets, reduction=reduction)
    elif loss_str.lower() == 'none':
        return torch.tensor(0., device=embedding.device)
    else:
        raise ValueError(f"loss '{loss_str}' not supported")
    return loss

def l2_loss(out, targets_or_ref_embedding, reduction='mean'):
    assert out.shape == targets_or_ref_embedding.shape, f'{out.shape} != {targets_or_ref_embedding.shape}'
    loss_per_sample = torch.sum((out - targets_or_ref_embedding)**2, dim=1)
    if reduction == 'mean': return torch.mean(loss_per_sample)
    elif reduction == 'none': return loss_per_sample
    else: return torch.sum(loss_per_sample)

def ce_loss(out_logits, class_targets, reduction='mean'):
    assert out_logits.shape[0] == class_targets.shape[0], (out_logits.shape, class_targets.shape)
    return F.cross_entropy(out_logits, class_targets, reduction=reduction if reduction != 'none' else 'mean')

if __name__ == '__main__':
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    args = parser.parse_args()
    if args.norm == 'linf':
        if args.eps > 1.0: args.eps /= 255.0
        # if args.stepsize_adv > 1.0 : args.stepsize_adv /= 255.0 # PGD stepsize often relative to eps
    print(f"Using eps: {args.eps} (potentially normalized for L_inf)")
    assert not any([isinstance(x, str) and x.lower() in ['true', 'false'] for x in vars(args).values()])
    if args.eval_freq > 0: assert args.eval_freq % args.log_freq == 0
    
    pretrained_short_name = os.path.basename(args.pretrained).replace('.pth','') if args.pretrained and os.path.exists(args.pretrained) else args.pretrained
    random_suffix = ''.join(random.choices(string.ascii_letters + string.digits, k=5))
    args.finetuned_model_name = (f"{args.clip_model_name.replace('/', '_')}_{pretrained_short_name}_"
                                 f"{args.dataset}_loss{args.loss}_eps{str(args.eps).replace('.', 'p')}_"
                                 f"{args.experiment_name}_{random_suffix}")
    args.output_dir = os.path.join(args.output_dir, args.finetuned_model_name)
    main(args)