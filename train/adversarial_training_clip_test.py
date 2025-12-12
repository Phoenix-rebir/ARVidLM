import sys
import os
project_root_train_script = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root_train_script not in sys.path:
    sys.path.append(project_root_train_script)

from train.datasets import COCOFlickrDataset, ImageNetDataset
from CLIP_eval.eval_utils import load_clip_model, get_text_embeddings # IMPORTING THE SIMPLIFIED VERSION

open_flamingo_path = os.path.join(project_root_train_script, "open_flamingo")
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
import json
import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from training.scheduler import cosine_lr
from torchvision import transforms
try:
    from open_flamingo.eval.classification_utils import IMAGENET_1K_CLASS_ID_TO_LABEL
except ImportError:
    print("Warning: Could not import IMAGENET_1K_CLASS_ID_TO_LABEL from open_flamingo. Using a dummy.")
    IMAGENET_1K_CLASS_ID_TO_LABEL = {i: str(i) for i in range(1000)}

from train.pgd_train import pgd
from train.apgd_train import apgd_train as apgd
import wandb
from train.utils import init_wandb, AverageMeter
from train.sam_data import SamData
try:
    from open_flamingo.eval.models.utils import unwrap_model
except ImportError:
    print("Warning: Could not import unwrap_model from open_flamingo. Defining a fallback.")
    def unwrap_model(model): return model.module if hasattr(model, "module") else model
from train.utils import str2bool
import argparse

print("--- Python Environment for Training Script (Top of File) ---")
print(f"Python Executable: {sys.executable}")
print(f"Python Version: {sys.version}")
try:
    print(f"open_clip Path: {open_clip.__file__}")
    from importlib.metadata import version
    print(f"open_clip Version: {version('open-clip-torch')}")
except Exception as e: print(f"Could not get open_clip version or path: {e}")
print(f"Initial sys.path: {sys.path}")
print("----------------------------------------------------")

parser = argparse.ArgumentParser()
parser.add_argument('--clip_model_name', type=str, default="ViT-g-14", help='e.g., ViT-g-14, ViT-L-14')
parser.add_argument('--pretrained', type=str, default="/desay2PB/ct/dev/johntime/CLIP-ViT-g-14-laion2B-s12B-b42K/",
                    help="Pretrained source: 'openai', a tag like 'laion2b_s12B_b42K', or path to LOCAL MODEL DIRECTORY")
parser.add_argument('--dataset', type=str, default='imagenet')
parser.add_argument('--template', type=str, default='std')
parser.add_argument('--imagenet_root', type=str, default='/desay2PB/ct/dev/johntime/imagenet_test/', help='Imagenet root directory with train/ and val/ subdirs')
parser.add_argument('--output_normalize', type=str2bool, default=True, help='Normalize final visual embedding from finetuned model')
parser.add_argument('--start_step', type=int, default=0)
parser.add_argument('--optimizer_state', type=str, default='')
parser.add_argument('--steps', type=int, default=100) # Short for testing
parser.add_argument('--warmup', type=int, default=10) # Short for testing
parser.add_argument('--batch_size', type=int, default=2)
parser.add_argument('--loss', type=str, default='ce', help='ce, l2') # CE is good with pretrained text tower
parser.add_argument('--loss_clean', type=str, default='none', help='ce, l2')
parser.add_argument('--clean_weight', type=float, default=0.)
parser.add_argument('--trades', type=str2bool, default=False)
parser.add_argument('--opt', type=str, default='adamw', help='sgd, adamw')
parser.add_argument('--momentum_sgd', type=float, default=0.9)
parser.add_argument('--lr', type=float, default=1e-6)
parser.add_argument('--wd', type=float, default=1e-4)
parser.add_argument('--attack', type=str, default='pgd', help='pgd, apgd, none')
parser.add_argument('--inner_loss', type=str, default='ce', help='ce, l2 for attack generation')
parser.add_argument('--norm', type=str, default='linf', help='linf, l2')
parser.add_argument('--eps', type=float, default=4, help='Epsilon for Linf (0-255 scale) or L2')
parser.add_argument('--iterations_adv', type=int, default=5)
parser.add_argument('--stepsize_adv', type=float, default=1., help='Stepsize for PGD (0-255 scale if eps is also)')
parser.add_argument('--wandb', type=str2bool, default=False)
parser.add_argument('--experiment_name', type=str, default='OpenCLIP_ViTg14_direct')
parser.add_argument('--overwrite', type=str2bool, default=True)
parser.add_argument('--log_freq', type=int, default=10)
parser.add_argument('--eval_freq', type=int, default=50)
parser.add_argument('--output_dir', type=str, default="./output_finetune_openclip")
parser.add_argument('--save_checkpoints', type=str2bool, default=True)
parser.add_argument('--devices', type=str, default='0')

def l2_loss(out, targets_or_ref_embedding, reduction='mean'):
    assert out.shape == targets_or_ref_embedding.shape, f'{out.shape} != {targets_or_ref_embedding.shape}'
    loss_per_sample = torch.sum((out - targets_or_ref_embedding)**2, dim=1)
    if reduction == 'mean': return torch.mean(loss_per_sample)
    elif reduction == 'sum': return torch.sum(loss_per_sample)
    elif reduction == 'none': return loss_per_sample
    else: raise ValueError(f"Unsupported reduction type: {reduction} for l2_loss")

def ce_loss(out_logits, class_targets, reduction='mean'):
    assert out_logits.shape[0] == class_targets.shape[0], (out_logits.shape, class_targets.shape)
    return F.cross_entropy(out_logits, class_targets, reduction=reduction)

def compute_loss(loss_str, embedding, targets, embedding_orig_ref, logit_scale,
                 embedding_text_labels_norm=None, reduction='mean'):
    if loss_str.lower() == 'l2':
        loss = l2_loss(out=embedding, targets_or_ref_embedding=embedding_orig_ref, reduction=reduction)
    elif loss_str.lower() == 'ce':
        if embedding_text_labels_norm is None: raise ValueError("text_labels required for CE loss.")
        # Assuming 'embedding' is already normalized if output_normalize=True for the model
        logits = (embedding @ embedding_text_labels_norm) * logit_scale
        loss = ce_loss(out_logits=logits, class_targets=targets, reduction=reduction)
    elif loss_str.lower() == 'none': return torch.tensor(0., device=embedding.device)
    else: raise ValueError(f"loss '{loss_str}' not supported")
    return loss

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
    if args.wandb: init_wandb(project_name='clip-finetune-lavis-base', model_name=args.finetuned_model_name, config=vars(args))
    else: wandb.init(mode='disabled')
    print(f"Effective Arguments:\n{'-' * 20}"); [print(f"{k}: {v}") for k,v in vars(args).items()]; print(f"{'-' * 20}")
    if args.overwrite and os.path.exists(args.output_dir) and args.output_dir not in ["/", os.path.expanduser("~")]: shutil.rmtree(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True); os.makedirs(os.path.join(args.output_dir, 'checkpoints'), exist_ok=True)
    with open(os.path.join(args.output_dir, 'args.json'), 'w') as f: json.dump(vars(args), f, indent=2)

    if args.devices: os.environ['CUDA_VISIBLE_DEVICES'] = args.devices
    num_gpus_pytorch_sees = torch.cuda.device_count()
    main_device_torch = torch.device("cuda:0" if torch.cuda.is_available() and num_gpus_pytorch_sees > 0 else "cpu")
    num_gpus_for_dp = 0; dp_device_ids_list = None
    if main_device_torch.type == 'cuda':
        if args.devices:
            specified_gpus_rel_idx = [int(d.strip()) for d in args.devices.split(',')]
            num_gpus_for_dp = len(specified_gpus_rel_idx)
            if any(idx >= num_gpus_pytorch_sees for idx in specified_gpus_rel_idx): raise ValueError(f"Invalid rel device ID in --devices")
            dp_device_ids_list = specified_gpus_rel_idx
            main_device_torch = torch.device(f"cuda:{dp_device_ids_list[0]}")
        else: num_gpus_for_dp = 1
    print(f"Main device: {main_device_torch}, PyTorch sees {num_gpus_pytorch_sees} GPUs, Using {num_gpus_for_dp} for DP.")

    print(f"Loading base open_clip model: arch='{args.clip_model_name}', pretrained_source='{args.pretrained}'")
    model_full_clip, preprocessor_no_norm, normalize_transform = load_clip_model(
        clip_model_name=args.clip_model_name,
        pretrained=args.pretrained # This should be the path to your LOCAL DOWNLOADED MODEL DIRECTORY
    )
    model_full_clip.to(main_device_torch)
    print(f"Loaded full CLIP model '{args.clip_model_name}' from '{args.pretrained}' and moved to {main_device_torch}.")

    model_orig_visual_part = copy.deepcopy(model_full_clip.visual)
    model_orig_wrapped = ClipVisionModel(model_visual_part=model_orig_visual_part, args=args, normalize_transform=normalize_transform)
    model_orig_wrapped.to(main_device_torch)
    if num_gpus_for_dp > 1 : model_orig_wrapped = torch.nn.DataParallel(model_orig_wrapped, device_ids=dp_device_ids_list)
    model_orig_wrapped.eval()

    model_to_finetune_wrapped = ClipVisionModel(model_visual_part=model_full_clip.visual, args=args, normalize_transform=normalize_transform)
    model_to_finetune_wrapped.to(main_device_torch)
    if num_gpus_for_dp > 1: model_to_finetune_wrapped = torch.nn.DataParallel(model_to_finetune_wrapped, device_ids=dp_device_ids_list)

    if args.dataset == 'imagenet':
        train_path = os.path.join(args.imagenet_root, 'train')
        val_path = os.path.join(args.imagenet_root, 'val')
        if not os.path.exists(train_path): raise FileNotFoundError(f"Train dir not found: {train_path}")
        if not os.path.exists(val_path): raise FileNotFoundError(f"Val dir not found: {val_path}")
        dataset_train = ImageNetDataset(root=train_path, transform=preprocessor_no_norm)
        dataset_eval = ImageNetDataset(root=val_path, transform=preprocessor_no_norm)
    else: raise ValueError(f"Dataset {args.dataset} not supported.")
    dataloader_train = DataLoader(dataset_train, batch_size=args.batch_size, shuffle=True, num_workers=8, drop_last=True, pin_memory=True)
    dataloader_eval = DataLoader(dataset_eval, batch_size=args.batch_size, shuffle=False, num_workers=8, drop_last=False, pin_memory=True)

    print(f"Generating text embeddings using text tower from '{args.clip_model_name}@{args.pretrained}'...")
    embedding_text_labels_norm = get_text_embeddings(
         clip_model_with_text_encoder=model_full_clip,
         dataset_name_or_texts_list='imagenet'
    )
    embedding_text_labels_norm = embedding_text_labels_norm.to(main_device_torch)
    print(f"Generated text embeddings on {embedding_text_labels_norm.device}, shape: {embedding_text_labels_norm.shape}")

    params_to_optimize = unwrap_model(model_to_finetune_wrapped).model.parameters()
    if args.opt == 'adamw': optimizer = torch.optim.AdamW(params_to_optimize, lr=args.lr, weight_decay=args.wd)
    else: optimizer = torch.optim.SGD(params_to_optimize, lr=args.lr, momentum=args.momentum_sgd, weight_decay=args.wd)
    if args.optimizer_state and os.path.exists(args.optimizer_state):
        optimizer.load_state_dict(torch.load(args.optimizer_state, map_location=main_device_torch))
    scheduler = cosine_lr(optimizer, args.lr, args.warmup, args.steps)
    args.total_epochs = args.steps / len(dataloader_train) if len(dataloader_train) > 0 else float('inf')
    print(f'Training for approx {args.total_epochs:.2f} epochs.')

    step_total = args.start_step; current_epoch = 0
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

    final_model_path = os.path.join(args.output_dir, 'checkpoints', f'final_visual_encoder_{args.clip_model_name.replace("/","_")}.pt')
    torch.save(unwrap_model(model_to_finetune_wrapped).model.state_dict(), final_model_path)
    print(f"Saved final finetuned visual encoder to {final_model_path}")
    print("Training finished.")


def train_one_epoch(
        step_total, model_being_trained, model_orig_reference, dataloader_train, optimizer, scheduler,
        embedding_text_labels_norm, args, current_epoch, main_device, dataloader_eval=None
):
    # ... (train_one_epoch body from your last provided file, ensure it's correct) ...
    # ... (especially the pgd/apgd calls and loss calculations) ...
    model_orig_reference.eval(); model_being_trained.train()
    loss_meter = AverageMeter('loss_adv'); cos_sim_meter = AverageMeter('cos_sim_adv')
    if args.clean_weight > 0: loss_clean_meter = AverageMeter('loss_clean'); cos_sim_clean_meter = AverageMeter('cos_sim_clean')
    acc_meter = AverageMeter('acc_clean'); racc_meter = AverageMeter('acc_robust')
    epoch_start_time = time.time()

    for i, batch_data in enumerate(dataloader_train):
        if isinstance(batch_data, (list, tuple)) and len(batch_data) == 2: data_unnormalized, targets = batch_data; is_classification = True
        else: data_unnormalized = batch_data; targets = None; is_classification = False
        data_unnormalized = data_unnormalized.to(main_device); n_samples = data_unnormalized.shape[0]
        if is_classification and targets is not None: targets = targets.to(main_device)

        with torch.no_grad():
            embedding_orig_ref_batch = model_orig_reference(vision_input_unnormalized=data_unnormalized, output_normalize=args.output_normalize)
        
        current_model_logit_scale = 100.0 # Placeholder for logit_scale

        loss_inner_wrapper = ComputeLossWrapper(
            embedding_orig_ref=embedding_orig_ref_batch,
            embedding_text_labels_norm=embedding_text_labels_norm if args.inner_loss.lower() == 'ce' else None,
            reduction='none' if args.attack.lower() == 'apgd' else 'mean', loss=args.inner_loss,
            logit_scale=current_model_logit_scale
        )
        model_being_trained.eval()
        if args.attack.lower() == 'pgd':
            output_normalize_for_loss_fn = True if args.inner_loss.lower() == 'ce' else args.output_normalize
            data_adv_unnormalized = pgd(
                forward=model_being_trained, loss_fn=loss_inner_wrapper, data_clean=data_unnormalized, targets=targets,
                norm=args.norm, eps=args.eps, iterations=args.iterations_adv, stepsize=args.stepsize_adv,
                output_normalize=output_normalize_for_loss_fn, perturbation=None, mode='max', verbose=False
            )
        elif args.attack.lower() == 'apgd':
             data_adv_unnormalized = apgd(model=model_being_trained, loss_fn=loss_inner_wrapper, x_unnormalized=data_unnormalized, 
                                          y_targets=targets, norm=args.norm, eps=args.eps, n_iter=args.iterations_adv, verbose=False)
        elif args.attack.lower() == 'none': data_adv_unnormalized = data_unnormalized.clone()
        else: raise ValueError(f"Attack {args.attack} not supported.")
        del loss_inner_wrapper; model_being_trained.train()

        embedding_clean = model_being_trained(data_unnormalized, output_normalize=args.output_normalize)
        loss_val_clean = torch.tensor(0., device=main_device)
        if args.clean_weight > 0.0:
            loss_val_clean = compute_loss(loss_str=args.loss_clean, embedding=embedding_clean, targets=targets if args.loss_clean == 'ce' else embedding_orig_ref_batch, embedding_orig_ref=embedding_orig_ref_batch, logit_scale=current_model_logit_scale, embedding_text_labels_norm=embedding_text_labels_norm if args.loss_clean == 'ce' else None, reduction='mean')
            if args.clean_weight > 0: loss_clean_meter.update(loss_val_clean.item(), n_samples)
        embedding_adv = model_being_trained(data_adv_unnormalized, output_normalize=args.output_normalize)
        ref_for_adv_loss = embedding_orig_ref_batch
        if args.trades and args.loss.lower() == 'l2': ref_for_adv_loss = embedding_clean.detach()
        loss_val_adv = compute_loss(loss_str=args.loss, embedding=embedding_adv, targets=targets if args.loss == 'ce' else ref_for_adv_loss, embedding_orig_ref=ref_for_adv_loss, logit_scale=current_model_logit_scale, embedding_text_labels_norm=embedding_text_labels_norm if args.loss == 'ce' else None, reduction='mean')
        loss_total = (1.0 - args.clean_weight) * loss_val_adv + args.clean_weight * loss_val_clean
        loss_total.backward(); optimizer.step(); optimizer.zero_grad(); step_total += 1; scheduler(step_total)
        with torch.no_grad():
            cos_sim_adv_val = F.cosine_similarity(embedding_adv, embedding_orig_ref_batch, dim=1).mean(); cos_sim_meter.update(cos_sim_adv_val.item(), n_samples)
            if args.clean_weight > 0: cos_sim_clean_val = F.cosine_similarity(embedding_clean, embedding_orig_ref_batch, dim=1).mean(); cos_sim_clean_meter.update(cos_sim_clean_val.item(), n_samples)
            if is_classification and targets is not None:
                logits_adv = (F.normalize(embedding_adv, dim=-1) @ embedding_text_labels_norm) * current_model_logit_scale; racc_val = compute_acc(logits_adv, targets); racc_meter.update(racc_val, n_samples)
                logits_clean = (F.normalize(embedding_clean, dim=-1) @ embedding_text_labels_norm) * current_model_logit_scale; acc_val = compute_acc(logits_clean, targets); acc_meter.update(acc_val, n_samples)
            else: acc_val, racc_val = None, None
        loss_meter.update(loss_val_adv.item(), n_samples)
        eval_logs = {}
        if dataloader_eval and args.eval_freq > 0 and (step_total % args.eval_freq == 0):
            model_being_trained.eval()
            try:
                eval_data_unnormalized, eval_targets = next(iter(dataloader_eval))
                eval_data_unnormalized, eval_targets = eval_data_unnormalized.to(main_device), eval_targets.to(main_device)
                eval_loss_wrapper = ComputeLossWrapper(None, embedding_text_labels_norm,'none','ce',current_model_logit_scale)
                eval_data_adv_unnormalized = apgd(model_being_trained, loss_fn=eval_loss_wrapper, x_unnormalized=eval_data_unnormalized, y_targets=eval_targets, norm=args.norm, eps=args.eps, n_iter=20, verbose=False)
                with torch.no_grad():
                    eval_embedding_adv_norm = model_being_trained(eval_data_adv_unnormalized, output_normalize=True)
                    eval_logits_adv = (eval_embedding_adv_norm @ embedding_text_labels_norm) * current_model_logit_scale; eval_racc = compute_acc(eval_logits_adv, eval_targets)
                    eval_embedding_clean_norm = model_being_trained(eval_data_unnormalized, output_normalize=True)
                    eval_logits_clean = (eval_embedding_clean_norm @ embedding_text_labels_norm) * current_model_logit_scale; eval_acc = compute_acc(eval_logits_clean, eval_targets)
                    eval_cos_sim = F.cosine_similarity(eval_embedding_adv_norm, eval_embedding_clean_norm, dim=1).mean()
                eval_logs['eval/racc']=eval_racc; eval_logs['eval/acc']=eval_acc; eval_logs['eval/cos_sim']=eval_cos_sim.item()
                print(f'[Eval @ step {step_total}] Acc: {eval_acc:.2f}% | Robust Acc: {eval_racc:.2f}% | CosSim: {eval_cos_sim.item():.3f}')
            except StopIteration: print("Eval dataloader exhausted for this epoch.")
            model_being_trained.train()
        current_lr = optimizer.param_groups[0].get('lr')
        if step_total % args.log_freq == 0:
            log_str_list = [f"[Epoch {current_epoch} | Step {step_total}/{args.steps}]", f"LR: {current_lr:.2e}", f"LossAdv: {loss_val_adv.item():.4f} (avg: {loss_meter.avg:.4f})", f"CosSimAdv: {cos_sim_adv_val.item():.3f} (avg: {cos_sim_meter.avg:.3f})"]
            if args.clean_weight > 0: log_str_list.extend([f"LossClean: {loss_val_clean.item():.4f} (avg: {loss_clean_meter.avg:.4f})", f"CosSimClean: {cos_sim_clean_val.item():.3f} (avg: {cos_sim_clean_meter.avg:.3f})"])
            if is_classification and acc_val is not None: log_str_list.extend([f"AccClean: {acc_val:.2f}% (avg: {acc_meter.avg:.2f}%)", f"AccRobust: {racc_val:.2f}% (avg: {racc_meter.avg:.2f}%)"])
            print(" | ".join(log_str_list)); log_data_wandb = {'train/step': step_total, 'train/epoch': current_epoch + i / len(dataloader_train), 'train/lr': current_lr, 'train/loss_adv': loss_val_adv.item(), 'train/loss_adv_avg': loss_meter.avg, 'train/cos_sim_adv': cos_sim_adv_val.item(), 'train/cos_sim_adv_avg': cos_sim_meter.avg};
            if args.clean_weight > 0: log_data_wandb.update({'train/loss_clean': loss_val_clean.item(), 'train/loss_clean_avg': loss_clean_meter.avg, 'train/cos_sim_clean': cos_sim_clean_val.item(), 'train/cos_sim_clean_avg': cos_sim_clean_meter.avg})
            if is_classification and acc_val is not None: log_data_wandb.update({'train/acc_clean': acc_val, 'train/acc_clean_avg': acc_meter.avg, 'train/acc_robust': racc_val, 'train/acc_robust_avg': racc_meter.avg})
            log_data_wandb.update(eval_logs); wandb.log(log_data_wandb)
        if args.save_checkpoints and args.steps > 0 and (step_total % (args.steps // 10 if args.steps >=10 else args.steps) == 0 or step_total == args.steps):
            if (args.steps // 10 == 0 and step_total != args.steps) : pass
            else: ckpt_path = os.path.join(args.output_dir, 'checkpoints', f'step_{step_total}.pt'); opt_path = os.path.join(args.output_dir, 'checkpoints', f'step_{step_total}_opt.pt'); torch.save(unwrap_model(model_being_trained).model.state_dict(), ckpt_path); torch.save(optimizer.state_dict(), opt_path); print(f"Saved checkpoint at step {step_total}")
        if step_total % 200 == 0: fb_ckpt_path = os.path.join(args.output_dir, 'checkpoints', f'fallback_latest.pt'); fb_opt_path = os.path.join(args.output_dir, 'checkpoints', f'fallback_latest_opt.pt'); torch.save(unwrap_model(model_being_trained).model.state_dict(), fb_ckpt_path); torch.save(optimizer.state_dict(), fb_opt_path)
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

if __name__ == '__main__':
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    args = parser.parse_args()
    if args.norm.lower() == 'linf' and args.eps > 1.0:
        print(f"Normalizing L_inf eps from {args.eps} to {args.eps/255.0}")
        args.eps /= 255.0
    if args.attack.lower() == 'pgd':
        if args.stepsize_adv >= 1.0 and args.eps <= 1.0:
             original_stepsize = args.stepsize_adv
             args.stepsize_adv = original_stepsize / 255.0
             print(f"Normalized PGD stepsize_adv from {original_stepsize} to {args.stepsize_adv}")
        elif args.stepsize_adv > args.eps or (args.stepsize_adv == 1.0 and args.eps < 0.1) :
             args.stepsize_adv = args.eps * 2.0 / args.iterations_adv
             print(f"Adjusted PGD stepsize_adv heuristically to {args.stepsize_adv} (eps={args.eps}, iters={args.iterations_adv})")
    print(f"Using eps: {args.eps}, PGD stepsize_adv: {args.stepsize_adv} (after potential normalization)")
    assert not any([isinstance(x, str) and x.lower() in ['true', 'false'] for x in vars(args).values()])
    if args.eval_freq > 0: assert args.eval_freq % args.log_freq == 0
    
    pretrained_name_part = os.path.basename(args.pretrained).replace('.pth','') if args.pretrained and args.pretrained.lower()!='openai' and os.path.exists(args.pretrained) else str(args.pretrained).replace('/','_')
    random_suffix = ''.join(random.choices(string.ascii_letters + string.digits, k=5))
    args.finetuned_model_name = (f"{args.clip_model_name.replace('/', '_')}_{pretrained_name_part}_"
                                 f"{args.dataset}_loss{args.loss}_eps{str(args.eps).replace('.', 'p')}_"
                                 f"{args.experiment_name}_{random_suffix}")
    args.output_dir = os.path.join(args.output_dir, args.finetuned_model_name)
    main(args)