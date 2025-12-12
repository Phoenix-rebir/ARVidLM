# (此处省略你原始的 import 块中重复导入——保持一致)
import sys
import os
project_root_train_script = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root_train_script not in sys.path:
    sys.path.append(project_root_train_script)

import os, sys
sys.path.append(os.getcwd())
from train.datasets import COCOFlickrDataset, ImageNetDataset
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(project_root)

sys.path.append("open_flamingo")
import os
import shutil
import time
import string
import random

import numpy as np
# import open_clip
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from CLIP_benchmark.clip_benchmark.metrics.linear_probe import cosine_lr
from torchvision import transforms
from open_flamingo.eval.classification_utils import IMAGENET_1K_CLASS_ID_TO_LABEL

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(project_root)
from train.pgd_train import pgd
from train.apgd_train import apgd_train as apgd
from train.utils import init_wandb, AverageMeter
from train.sam_data import SamData
from open_flamingo.eval.models.utils import unwrap_model
from train.utils import str2bool

from lavis.models import load_model_and_preprocess

import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--clip_model_name', type=str, default="ViT-g-14", help='ViT-L/14, ViT-B-32')
parser.add_argument('--pretrained', type=str, default="openai")
parser.add_argument('--dataset', type=str, default='imagenet')
parser.add_argument('--template', type=str, default='std')
parser.add_argument('--imagenet_root', type=str, default='/desay200T/ct/train_bundles/3rd_party/lyc_mllm/dataset/imagenet', help='Imagenet dataset root directory')
parser.add_argument('--output_normalize', type=str2bool, default=True, help='Whether the embedding is normalized')
parser.add_argument('--start_step', type=int, default=0, help='Start step for training')
parser.add_argument('--optimizer_state', type=str, default='', help='Optimizer state file path')
parser.add_argument('--steps', type=int, default=300, help='Number of training steps')
parser.add_argument('--warmup', type=int, default=500, help='Warmup steps')
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--loss', type=str, default='ce', help='ce, l2')
parser.add_argument('--loss_clean', type=str, default='none', help='ce, l2')
parser.add_argument('--clean_weight', type=float, default=0., help='Weight for clean loss')
parser.add_argument('--trades', type=str2bool, default=False, help='Use TRADES')
parser.add_argument('--opt', type=str, default='adamw', help='Optimizer type; sgd, adamw')
parser.add_argument('--momentum_sgd', type=float, default=0.9, help='Momentum for SGD optimizer')
parser.add_argument('--lr', type=float, default=1e-5, help='Learning rate')
parser.add_argument('--wd', type=float, default=1e-4, help='Weight decay')
parser.add_argument('--attack', type=str, default='none', help='Adversarial attack type')
parser.add_argument('--inner_loss', type=str, default='l2', help='Inner loss function for adversarial training')
parser.add_argument('--norm', type=str, default='linf', help='Norm for adversarial perturbation')
parser.add_argument('--eps', type=float, default=4, help='Epsilon for adversarial perturbation')
parser.add_argument('--iterations_adv', type=int, default=10, help='Iterations for adversarial attack')
parser.add_argument('--stepsize_adv', type=float, default=1., help='Step size for adversarial attack (no effect for apgd)')
parser.add_argument('--wandb', type=str2bool, default=False, help='Use Weights & Biases for logging')
parser.add_argument('--experiment_name', type=str, default='FARE4')
parser.add_argument('--overwrite', type=str2bool, default=False, help='Overwrite existing directory')
parser.add_argument('--log_freq', type=int, default=10, help='Logging frequency')
parser.add_argument('--eval_freq', type=int, default=10, help='Evaluation frequency')
parser.add_argument('--output_dir', type=str, default="/desay120T/ct/dev/uids1103/data/tandy/RobustVLM/outputdir/finetuned_malmm_visual_on_imagenet_data_ce_attack", help='Output directory')
parser.add_argument('--save_checkpoints', type=str2bool, default=True, help='Save 10 training checkpoints')
parser.add_argument('--devices', type=str, default='0,1', help='Device IDs for CUDA')

# --- QFORMER ADDED ---
parser.add_argument('--use_qformer', type=str2bool, default=True, help='Use Q-Former visual-text alignment')
parser.add_argument('--q_align_weight', type=float, default=1.0, help='Weight of Q-Former alignment loss to main loss')
parser.add_argument('--q_project_dim', type=int, default=4096, help='Projection dim for Q-Former output to match text dim')
# -----------------------

def main(args):
    # print args
    print(f"Arguments:\n{'-' * 20}")
    for arg, value in vars(args).items():
        print(f"{arg}: {value}")
    print(f"{'-' * 20}")

    # setup dirs
    if args.overwrite:
        shutil.rmtree(args.output_dir, ignore_errors=True)
    os.makedirs(os.path.join(args.output_dir, 'checkpoints'), exist_ok=False)

    # write args to file
    with open(os.path.join(args.output_dir, 'args.txt'), 'w') as f:
        f.write(str(args))

    main_device = 0

    # 投影层保证后续的矩阵运算
    projection = torch.nn.Linear(1408, 4096).to(main_device)

    # 这里我们没有加载原先clip对应的vit-g，而是直接加载了blip2_vicuna_instruct的模型
    # model_full 包含 visual_encoder, q_former, llm_model 等（如果 Lavis 实现中有的话）
    model_full, image_processor, _ = load_model_and_preprocess(name="blip2_vicuna_instruct_v2", model_type="vicuna7b", is_eval=True, device="cpu")

    # --- QFORMER: extract q_former & visual encoder if present ---
    q_former_module = None
    visual_encoder_module = None
    if hasattr(model_full, 'q_former'):
        q_former_module = model_full.q_former
        print("[QFORMER] found q_former in loaded model.")
    else:
        # some implementations nest q_former under .qformer, .q_former, or inside .vision_model; try common names
        for candidate in ['qformer', 'q_former', 'QFormer', 'vision_qformer']:
            if hasattr(model_full, candidate):
                q_former_module = getattr(model_full, candidate)
                print(f"[QFORMER] found q_former under attribute '{candidate}'.")
                break
    if hasattr(model_full, 'visual_encoder'):
        visual_encoder_module = model_full.visual_encoder
        print("[QFORMER] found visual_encoder in loaded model.")
    else:
        # try other common names
        for candidate in ['vision_model', 'vision_encoder', 'visual_model']:
            if hasattr(model_full, candidate):
                visual_encoder_module = getattr(model_full, candidate)
                print(f"[QFORMER] found visual encoder under attribute '{candidate}'.")
                break
    # If we didn't find them, we still proceed but will disable qformer usage later
    if q_former_module is None or visual_encoder_module is None:
        print("[QFORMER] WARNING: q_former or visual_encoder not found in loaded model_full — disabling Q-Former usage.")
        args.use_qformer = False
    # ---------------------------------------------------------

    if args.optimizer_state != '':
        assert args.start_step > 0
        assert str(args.start_step) in args.optimizer_state
        assert args.pretrained in ['', 'none']
        args.pretrained = args.optimizer_state.replace('_opt', '')

    # 这里又加载了一遍，但没有加载image_processor，应该是要后续和orig进行相应处理
    model, _, _ = load_model_and_preprocess(name="blip2_vicuna_instruct_v2", model_type="vicuna7b", is_eval=True, device="cpu")

    # 获取训练处理器的变换列表
    train_transforms = image_processor["train"].transform.transforms

    # 创建不包含normalize的预处理器（移除最后一个transform）
    preprocessor_without_normalize = transforms.Compose(train_transforms[:-1])

    # 提取normalize变换
    normalize = train_transforms[-1]
    del image_processor
    print(f'[preprocessor_without_normalize] {preprocessor_without_normalize}')
    print(f'[normalize] {normalize}')

    # get data
    if args.dataset == 'imagenet':
        dataset = ImageNetDataset(
            root=args.imagenet_root + '/train',
            transform=preprocessor_without_normalize,
        )

    elif args.dataset == 'segment_anything':
        dataset = SamData('/data/naman_deep_singh/datasets/newSAM', transform=preprocessor_without_normalize)
        print(dataset.__len__())
    elif args.dataset == 'coco':
        if os.path.exists('/mnt/datasets/coco'):
            image_dir_path = '/mnt/datasets/coco/train2017'
            annotations_path = '/mnt/datasets/coco/annotations/captions_train2017.json'
        elif os.path.exists('/mnt/lustre'):
            image_dir_path = '/mnt/lustre/hein/cschlarmann37/datasets/coco/train2017'
            annotations_path = '/mnt/lustre/hein/cschlarmann37/datasets/coco/annotations/captions_train2017.json'
        else:
            raise ValueError('COCO dataset not found')
        dataset = COCOFlickrDataset(
            image_dir_path=image_dir_path,
            annotations_path=annotations_path,
            transform=preprocessor_without_normalize
        )
    dataset_eval = ImageNetDataset(
        root=args.imagenet_root + '/val',
        transform=preprocessor_without_normalize,
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=8, drop_last=True)
    dataloader_eval = DataLoader(dataset_eval, batch_size=args.batch_size, shuffle=True, num_workers=8, drop_last=True)

    from transformers import AutoTokenizer
    import torch.nn.functional as F

    # 设置模板
    if args.template == 'std':
        template = 'This is a photo of a {}.'
    elif args.template == 'blurry':
        template = 'This is a blurry photo of a {}.'
    else:
        raise ValueError(f'Unknown template: {args.template}')

    print(f'template: {template}')
    # 加载 Vicuna tokenizer
    tokenizer = AutoTokenizer.from_pretrained("./vicuna-7b", use_fast=False)
    embed_tokens = model_full.llm_model.get_input_embeddings().to(main_device)

    # 如果 tokenizer 没有 pad_token，使用 eos_token 代替
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    embed_tokens = model_full.llm_model.get_input_embeddings() # nn.Embedding

    embedding_list = []
    texts = [template.format(label) for label in IMAGENET_1K_CLASS_ID_TO_LABEL.values()]
    batch_size = 32

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            encoded = tokenizer(batch_texts, return_tensors='pt', padding=True, truncation=True).to(main_device)
            input_ids = encoded['input_ids']
            attention_mask = encoded['attention_mask'].unsqueeze(-1)

            embeddings = embed_tokens(input_ids)    # [B, T, D]
            sum_embeddings = (embeddings * attention_mask).sum(dim=1)
            sum_mask = attention_mask.sum(dim=1).clamp(min=1e-9)
            pooled = sum_embeddings / sum_mask  # [B, D]
            pooled = F.normalize(pooled, dim=-1)

            embedding_list.append(pooled.cpu())

    path = r"/desay120T/ct/dev/uids1103/data/tandy/RobustVLM/outputdir/finetuned_malmm_visual_on_imagenet_data1013/ViT-g-14_openai_imagenet_ce_imagenet_FARE4_hxWWr/checkpoints/fallback_2000_ce.pt"
    state_dict = torch.load(path, map_location="cpu")

    embedding_text_labels_norm = torch.cat(embedding_list, dim=0).T.to('cuda') # [D, 1000]

    # --- BEFORE wrapping model_full into ClipVisionModel, keep a reference to q_former and visual encoder ---
    # q_former_module and visual_encoder_module 已在上面尝试提取
    # ---------------------------------------------------------

    model_full.cpu()
    model_orig = ClipVisionModel(model=model_full.visual_encoder, args=args, normalize=normalize)
    incompatible_keys = model_orig.load_state_dict(state_dict, strict=False)
    print("Missing keys:", incompatible_keys.missing_keys)
    print("Unexpected keys:", incompatible_keys.unexpected_keys)

    # --- QFORMER WRAPPER: create a wrapper that runs visual_encoder -> q_former -> projection ---
    class QFormerWrapper(torch.nn.Module):
        def __init__(self, visual_encoder, q_former, normalize_fn, project_dim=args.q_project_dim):
            super().__init__()
            self.visual_encoder = visual_encoder
            self.q_former = q_former
            self.normalize_fn = normalize_fn
            # explicit projection to match text embedding dim
            self.project = nn.Linear(1408 if hasattr(self.visual_encoder, 'output_dim')==False else 1408, project_dim)
            # If q_former already outputs desired dim, projection still safe
            # NOTE: proj dim chosen by args.q_project_dim (default 4096)

        def forward_qformer(self, vision):
            """
            Try several common calling conventions for q_former:
             - Some implementations expect image_features as encoder_hidden_states
             - Others expect precomputed visual embeddings
             - We attempt to call q_former robustly and raise a clear error if none match.
            """
            # first get visual embeddings from visual_encoder
            visual_feats = None
            # many visual encoders accept normalized images and return [B, seq_len, hidden]
            try:
                visual_feats = self.visual_encoder(self.normalize_fn(vision))
            except Exception as e_vis:
                # fallback: try passing vision directly
                try:
                    visual_feats = self.visual_encoder(vision)
                except Exception as e_vis2:
                    raise RuntimeError(f"visual_encoder forward failed with errors: {e_vis} | {e_vis2}")

            # if visual_feats is a tuple (some models return (x, other)), pick first
            if isinstance(visual_feats, tuple):
                visual_feats = visual_feats[0]
            # if 3D -> mean over seq dim
            if visual_feats.dim() == 3:
                # [B, seq_len, H] -> pool
                visual_pooled = visual_feats.mean(dim=1)
            else:
                visual_pooled = visual_feats

            # Now try q_former: different implementations exist. Try a few patterns.
            q_out = None
            if self.q_former is None:
                # no q_former available
                raise RuntimeError("Q-Former module missing but forward_qformer was called.")
            try:
                # common BLIP2-style API: q_former(encoder_hidden_states=visual_feats, ...) or q_former(visual_feats)
                # try passing encoder_hidden_states keyword
                q_out = self.q_former(encoder_hidden_states=visual_feats)
            except TypeError:
                try:
                    q_out = self.q_former(visual_feats)
                except TypeError:
                    try:
                        # some q_former expect (query_tokens, encoder_hidden_states)
                        # create placeholder query tokens if signature requires it.
                        # This is a generic attempt; you might replace with actual learned query tokens if available.
                        # We'll try to inspect q_former to find num query tokens
                        num_q = getattr(self.q_former, 'num_query_tokens', None) or 32
                        device = visual_feats.device
                        dummy_q = torch.randn(visual_feats.size(0), num_q, visual_feats.size(-1), device=device)
                        q_out = self.q_former(dummy_q, encoder_hidden_states=visual_feats)
                    except Exception as e_all:
                        raise RuntimeError(f"q_former forward attempts failed: {e_all}")

            # q_out might be a dict or tensor; try to extract tensor
            if isinstance(q_out, dict):
                # try common keys
                for k in ['last_hidden_state', 'last_hidden', 'hidden_states', 'logits']:
                    if k in q_out:
                        q_out = q_out[k]
                        break
                else:
                    # take first tensor-like field
                    for v in q_out.values():
                        if torch.is_tensor(v):
                            q_out = v
                            break

            # if q_out still has 3 dims (B, q_len, H), pool to single vector per image
            if q_out.dim() == 3:
                q_pooled = q_out.mean(dim=1)
            else:
                q_pooled = q_out

            # project to match text embedding dim
            proj = self.project(q_pooled)
            proj = F.normalize(proj, dim=-1)
            return proj

    # create QFormerWrapper if requested
    qformer_wrapper = None
    if args.use_qformer:
        if q_former_module is None or visual_encoder_module is None:
            print("[QFORMER] disabling use_qformer because modules not available.")
            args.use_qformer = False
        else:
            qformer_wrapper = QFormerWrapper(visual_encoder=visual_encoder_module, q_former=q_former_module, normalize_fn=normalize, project_dim=args.q_project_dim)
            # put qformer_wrapper to GPU later after we create model_orig/model
            print("[QFORMER] QFormerWrapper created.")

    if num_gpus > 1:
        model_orig = torch.nn.DataParallel(model_orig)
    model_orig.cuda()

    model = ClipVisionModel(model=model.visual_encoder, args=args, normalize=normalize)
    incompatible_keys = model.load_state_dict(state_dict, strict=False)
    print("Missing keys:", incompatible_keys.missing_keys)
    print("Unexpected keys:", incompatible_keys.unexpected_keys)
    if num_gpus > 1:
        model = torch.nn.DataParallel(model)
    model.cuda()

    # if qformer_wrapper exists, move to GPU and set train/eval based on args (we'll decide training mode later)
    if qformer_wrapper is not None:
        qformer_wrapper = qformer_wrapper.cuda()
        # By default allow qformer params to be trainable
        for p in qformer_wrapper.parameters():
            p.requires_grad = True

    # set optimizer (all params have requires_grad=True)
    params = list(unwrap_model(model).model.parameters())
    # include qformer params into optimizer if used
    if qformer_wrapper is not None:
        params = params + list(qformer_wrapper.parameters())

    if args.opt == 'adamw':
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    elif args.opt == 'sgd':
        optimizer = torch.optim.SGD(
            params,
            lr=args.lr,
            momentum=args.momentum_sgd,
            weight_decay=args.wd
        )
    else:
        raise ValueError(f'Optimizer {args.optimizer} not supported.')
    if args.optimizer_state != '':
        optimizer.load_state_dict(torch.load(args.optimizer_state))

    # # set scheduler
    scheduler = cosine_lr(optimizer, args.lr, args.warmup, args.steps)

    # compute amount of epochs
    total_epochs = args.steps / len(dataloader)
    print(f'train for {total_epochs} epochs')
    args.total_epochs = total_epochs

    # finetune
    step_total = args.start_step
    epoch = 0
    while step_total < args.steps:
        step_total = train_one_epoch(
            step_total,
            model=model,
            model_orig=model_orig,
            dataloader=dataloader,
            dataloader_eval=dataloader_eval,
            optimizer=optimizer,
            scheduler=scheduler,
            embedding_text_labels_norm=embedding_text_labels_norm,
            normalize=normalize,
            args=args,
            epoch=epoch,
            projection=projection,
            qformer_wrapper=qformer_wrapper  # pass wrapper into training loop
        )
        print(f'Epoch {epoch} done.')
        epoch += 1

    # save final model
    torch.save(unwrap_model(model).model.state_dict(), f'{args.output_dir}/checkpoints/final.pt')
    torch.save(optimizer.state_dict(), f'{args.output_dir}/checkpoints/final_opt.pt')

    if args.output_dir.endswith('_temp'):
        # rename temp dir to final dir
        os.rename(args.output_dir, args.output_dir[:-5])

# ------------------ below: unchanged classes/funcs with small edits to include qformer loss ------------------
import torch.nn as nn
import torch.nn.functional as F
class ClipVisionModel(torch.nn.Module):
    def __init__(self, model, args, normalize, projection_dim=4096):
        super().__init__()
        self.model = model
        self.args = args
        self.normalize = normalize
        self.projection = nn.Linear(1408, projection_dim)

    def forward(self, vision, output_normalize):
        embedding = self.model(self.normalize(vision))  # [B, seq_len, 1408]
        if embedding.dim() == 3:
            embedding = embedding.mean(dim=1)  # [B, 1408]
        embedding = self.projection(embedding)  # [B, 4096]
        if output_normalize:
            embedding = F.normalize(embedding, dim=-1)
        return embedding

class ComputeLossWrapper:
    def __init__(self, embedding_orig, embedding_text_labels_norm, reduction='mean', loss=None,
                 logit_scale=100.):
        self.embedding_orig = embedding_orig
        self.embedding_text_labels_norm = embedding_text_labels_norm
        self.reduction = reduction
        self.loss_str = loss
        self.logit_scale = logit_scale

    def __call__(self, embedding, targets):
        return compute_loss(
            loss_str=self.loss_str, embedding=embedding, targets=targets,
            embedding_orig=self.embedding_orig, logit_scale=self.logit_scale,
            embedding_text_labels_norm=self.embedding_text_labels_norm, reduction=self.reduction
            )

def train_one_epoch(
        step_total, model, model_orig, dataloader, optimizer, scheduler, normalize,
        embedding_text_labels_norm, args, epoch, dataloader_eval=None, projection=None, qformer_wrapper=None
):
    # DataParallel
    model_orig.eval()
    for param in model_orig.parameters():
        param.requires_grad = False
    # 解冻 projection 层的参数（先获取 DataParallel 包装的原始模型）
    if hasattr(model_orig.module, 'projection'):
        for param in model_orig.module.projection.parameters():
            param.requires_grad = True
    # 确保 model_orig 的 projection 层在训练模式（同样要通过 module 获取原始模型的 projection 层）
    if hasattr(model_orig, 'module'):
        try:
            model_orig.module.projection.train()
        except:
            pass

    # model_orig.eval()
    # for param in model_orig.parameters():
    #     param.requires_grad = False

    # # 解冻 projection 层的参数（单卡模式直接访问，无需通过 module）
    # if hasattr(model_orig, 'projection'):
    #     for param in model_orig.projection.parameters():
    #         param.requires_grad = True

    # # 确保 projection 层在训练模式（单卡模式直接访问）
    # try:
    #     model_orig.projection.train()
    # except:
    #     pass

    for param in list(model.parameters())[-12:]:
        param.requires_grad = True
    print("Trainable parameters:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"{name}: {param.shape}")
    # also print qformer params if used
    if qformer_wrapper is not None:
        print("[QFORMER] Trainable QFormer parameters:")
        for name, param in qformer_wrapper.named_parameters():
            if param.requires_grad:
                print(f"qformer.{name}: {param.shape}")

    model.train()
    if qformer_wrapper is not None:
        qformer_wrapper.train()

    loss_meter = AverageMeter('loss')
    cos_sim_meter = AverageMeter('cos-sim')
    acc_meter = AverageMeter('acc')
    racc_meter = AverageMeter('racc')

    epoch_start_time = time.time()
    for i, (data, targets) in enumerate(dataloader):
        is_classification = isinstance(targets, torch.Tensor)
        data = data.cuda()
        n_samples = data.shape[0]
        if is_classification:
            targets = targets.cuda()

        with torch.no_grad():
            embedding_orig = model_orig(vision=data, output_normalize=args.output_normalize)

        # loss for the attack
        loss_inner_wrapper = ComputeLossWrapper(
            embedding_orig, embedding_text_labels_norm,
            reduction='none' if args.attack == 'apgd' else 'mean', loss=args.inner_loss,
            logit_scale=100.
            )
        model.eval()

        if args.attack == 'pgd':
            data_adv = pgd(
                forward=model,
                loss_fn=loss_inner_wrapper,
                data_clean=data,
                targets=targets,
                norm=args.norm,
                eps=args.eps,
                iterations=args.iterations_adv,
                stepsize=args.stepsize_adv,
                output_normalize=args.output_normalize,
                perturbation=torch.zeros_like(data).uniform_(-args.eps, args.eps).requires_grad_(True),
                mode='max',
                verbose=False
            )
        elif args.attack == 'apgd':
            data_adv = apgd(
                model=model,
                loss_fn=loss_inner_wrapper,
                x=data,
                y=targets,
                norm=args.norm,
                eps=args.eps,
                n_iter=args.iterations_adv,
                verbose=True
            )
        elif args.attack == 'none':
            data_adv = data

        del loss_inner_wrapper
        model.train()

        embedding_clean = model(data, output_normalize=args.output_normalize)

        if args.clean_weight > 0.:
            loss_clean = compute_loss(
                loss_str=args.loss_clean, embedding=embedding_clean, targets=targets,
                embedding_orig=embedding_orig, logit_scale=100., embedding_text_labels_norm=None
                )
        else:
            loss_clean = torch.tensor(0.0, device=embedding_clean.device, requires_grad=True)
        embedding_adv = model(data_adv, output_normalize=args.output_normalize)

        # --- Q-Former: compute q_logits and q_loss if enabled ---
        q_loss = torch.tensor(0.0, device=embedding_adv.device)
        if args.use_qformer and qformer_wrapper is not None:
            # qformer processes raw images internally (visual encoder inside QFormerWrapper)
            q_preds = qformer_wrapper.forward_qformer(data)  # [B, proj_dim] already normalized
            # compute logits against text label embeddings (embedding_text_labels_norm is [D, num_classes])
            # ensure dims match: q_preds [B, proj_dim], embedding_text_labels_norm [D, C]
            if q_preds.shape[1] != embedding_text_labels_norm.shape[0]:
                # if mismatch, try projecting embedding_text_labels_norm to q_preds dim or vice versa.
                # Here we attempt to project q_preds to text dim by a small linear layer on the fly (not ideal).
                # Better: set args.q_project_dim == text embedding dim (default 4096)
                # For now assume dims match; otherwise raise clear error
                raise RuntimeError(f"Dimension mismatch between q_preds ({q_preds.shape[1]}) and text embeddings ({embedding_text_labels_norm.shape[0]}). Please set --q_project_dim to match text embedding dim.")
            logits_q = q_preds @ embedding_text_labels_norm  # [B, C]
            if args.loss == 'ce':
                q_loss = ce(logits_q, targets, reduction='mean')
            elif args.loss == 'l2':
                # if embedding_orig exists, we could compute L2 against embedding_orig (after projection)
                # fallback: use CE by default
                q_loss = ce(logits_q, targets, reduction='mean')
            else:
                q_loss = ce(logits_q, targets, reduction='mean')

        del data, data_adv  # free memory for now

        if args.trades:
            embedding_clean_no_grad = embedding_clean.detach().clone()
            embedding_orig.cpu()

        loss = compute_loss(
            loss_str=args.loss, embedding=embedding_adv, targets=targets,
            embedding_orig=embedding_orig if not args.trades else embedding_clean_no_grad,
            logit_scale=100., embedding_text_labels_norm=embedding_text_labels_norm
            )
        # combine losses: main adversarial loss + qformer alignment weighted
        loss_total = args.clean_weight * loss_clean + (1 - args.clean_weight) * loss
        if args.use_qformer:
            loss_total = loss_total + args.q_align_weight * q_loss

        loss_total.backward()
        optimizer.step()
        optimizer.zero_grad()
        step_total += 1
        scheduler(step_total)

        # logging (unchanged but now include q_loss in logs)
        with torch.no_grad():
            embedding_orig.cuda()
            cos_sim_clean = F.cosine_similarity(embedding_clean, embedding_orig, dim=1).mean()
            cos_sim = F.cosine_similarity(embedding_adv, embedding_orig, dim=1).mean()
            if is_classification:
                logits_adv = embedding_adv @ embedding_text_labels_norm
                racc = compute_acc(logits_adv, targets)
                embedding_clean_norm = F.normalize(embedding_clean, dim=1)
                logits_clean = embedding_clean_norm @ embedding_text_labels_norm
                acc = compute_acc(logits_clean, targets)
                acc_meter.update(acc, n_samples)
                racc_meter.update(racc, n_samples)
                del embedding_clean_norm, embedding_clean
            else:
                acc = None
                racc = None

        loss_meter.update(loss.item(), n_samples)
        cos_sim_meter.update(cos_sim.item(), n_samples)

        _acc = True
        if _acc == True:
            eval_logs = dict()
            if (step_total-1) % args.eval_freq == 0:
                model.eval()
                data_eval, targets_eval = next(iter(dataloader_eval))
                data_eval, targets_eval = data_eval.cuda(), targets_eval.cuda()

                with torch.no_grad():
                    # 只做干净评估，不跑 APGD
                    embedding_eval_norm = model(data_eval, output_normalize=True)
                    logits_eval = embedding_eval_norm @ embedding_text_labels_norm
                    acc_eval = compute_acc(logits_eval, targets_eval)

                eval_logs['eval/acc'] = acc_eval
                print(f'[eval-acc] {acc_eval:.2f}')
                model.train()

                # 清理
                del data_eval, targets_eval, embedding_eval_norm, logits_eval
        else:
            eval_logs = dict()
            if (step_total-1) % args.eval_freq == 0:
                model.eval()
                data_eval, targets_eval = next(iter(dataloader_eval))
                data_eval, targets_eval = data_eval.cuda(), targets_eval.cuda()
                loss_eval_wrapper = ComputeLossWrapper(
                    embedding_orig=None, embedding_text_labels_norm=embedding_text_labels_norm,
                    reduction='none', loss='ce', logit_scale=100.
                    )
                data_eval_adv = apgd(
                    model=model,
                    loss_fn=loss_eval_wrapper,
                    x_unnormalized=data_eval,
                    y_targets=targets_eval,
                    norm=args.norm,
                    eps=args.eps,
                    n_iter=50,
                    initial_stepsize=0.05 * args.eps if args.clean_weight > 0 else None,
                    verbose=False
                )
                with torch.no_grad():
                    embedding_adv_eval_norm = model(data_eval_adv, output_normalize=True)
                    logits_eval_adv = embedding_adv_eval_norm
                    racc_eval = compute_acc(logits_eval_adv, targets_eval)
                    embedding_eval_norm = model(data_eval, output_normalize=True)
                    logits_eval = embedding_eval_norm
                    acc_eval = compute_acc(logits_eval, targets_eval)
                    cos_sim_eval = F.cosine_similarity(embedding_adv_eval_norm, embedding_eval_norm, dim=1).mean()
                eval_logs['eval/racc'] = racc_eval
                eval_logs['eval/acc'] = acc_eval
                eval_logs['eval/cos-sim'] = cos_sim_eval
                print(f'[eval-acc] {acc_eval:.2f} [eval-racc] {racc_eval:.2f} [eval-cos-sim] {cos_sim_eval:.3f}')
                model.train()
                del data_eval_adv, data_eval, targets_eval, embedding_adv_eval_norm, logits_eval_adv, embedding_eval_norm, logits_eval

        lr_ = optimizer.param_groups[0].get('lr')
        if (step_total-1) % args.log_freq == 0:
            log_str = f'[step] {step_total} [lr] {lr_:.6f} [loss] {loss.item():.6f} [cos-sim] {cos_sim.item():.3f}'
            if is_classification:
                log_str += f' [acc] {acc:.2f} [racc] {racc:.2f}'
            print(log_str)
            log_data = {
                'step': step_total,
                'lr': lr_,
                'loss': loss.item(),
                'loss-total': loss_total.item(),
                'loss-q': q_loss.item() if isinstance(q_loss, torch.Tensor) else float(q_loss),
                'cos-sim-clean': cos_sim_clean.item(),
                'cos-sim': cos_sim.item(),
                'acc': acc,
                'racc': racc,
                'avg/loss': loss_meter.avg,
                'avg/cos-sim': cos_sim_meter.avg,
                'avg/acc': acc_meter.avg,
                'avg/racc': racc_meter.avg,
            }
            log_data.update(eval_logs)
            if (step_total-1) % (args.log_freq * 10) == 0:
                batch_average_time = (time.time() - epoch_start_time) / (i + 1) / (60**2)
                epoch_average_time = batch_average_time * len(dataloader)
                this_epoch_remaining = epoch_average_time - \
                                       (time.time() - epoch_start_time) / 60**2
                total_remaining = epoch_average_time * (args.total_epochs - epoch - i / len(dataloader))
                print(f'[epoch average time] {epoch_average_time:.2f} [this epoch remaining] '
                      f'{this_epoch_remaining:.2f} [total remaining] {total_remaining:.2f}')

                log_data.update({
                    'time/total-remaining': total_remaining,
                    'time/this-epoch-remaining': this_epoch_remaining,
                    'time/epoch-average-time': epoch_average_time,
                    'time/batch-average-time': batch_average_time,
                    'other/epoch': epoch + i / len(dataloader),
                })
            # wandb.log(log_data)

        # save 10 models over the course of training
        if args.save_checkpoints and (step_total % (args.steps // 10) == 0):
            torch.save(unwrap_model(model).model.state_dict(), f'{args.output_dir}/checkpoints/step_{step_total}.pt')
            torch.save(optimizer.state_dict(), f'{args.output_dir}/checkpoints/step_{step_total}_opt.pt')
        # every 200 steps, save a fallback model, which gets overwritten
        if step_total % 100 == 0:
            torch.save(unwrap_model(model).model.state_dict(), f'{args.output_dir}/checkpoints/fallback_{step_total}.pt')
            torch.save(optimizer.state_dict(), f'{args.output_dir}/checkpoints/fallback_{step_total}_opt.pt')
            # remove old fallback models
            for file in os.listdir(f'{args.output_dir}/checkpoints'):
                if file.startswith('fallback') and not str(step_total) in file:
                    os.remove(f'{args.output_dir}/checkpoints/{file}')

        if step_total >= args.steps:
            break

        torch.cuda.empty_cache()
    return step_total

@torch.no_grad()
def compute_acc(logits, targets):
    if logits.dim() == 3:
        logits = logits.mean(dim=1)  # [B, num_classes]
    preds = logits.argmax(dim=-1)    # [B]
    correct = (preds == targets).sum().item()
    acc = correct / targets.size(0) * 100
    return acc

def compute_loss(loss_str, embedding, targets, embedding_orig, logit_scale,
                 embedding_text_labels_norm=None, reduction='mean'):
    if loss_str == 'l2':
        loss = l2(out=embedding, targets=embedding_orig, reduction=reduction)
    elif loss_str == 'ce':
        if embedding.dim() == 3:
            embedding = embedding.mean(dim=1)
        embedding = F.normalize(embedding, dim=-1)
        logits = logit_scale * (embedding @ embedding_text_labels_norm)   # [B, num_classes]
        if targets.ndim == 2 and targets.shape[1] > 1:
            targets = targets.argmax(dim=1)
        loss = ce(
            out=logits,
            targets=targets,
            reduction=reduction
        )
    else:
        raise ValueError(f'loss {loss_str} not supported')
    return loss

def l2(out, targets, reduction='none'):
    assert out.shape == targets.shape, f'{out.shape} != {targets.shape}'
    assert out.shape[0] > 1
    squared_error_batch = F.mse_loss(out, targets, reduction='none')
    if reduction == 'mean':
        squared_error_batch = torch.mean(squared_error_batch.sum(dim=1))
    else:
        squared_error_batch = squared_error_batch.sum(dim=1)
        assert squared_error_batch.shape == (out.shape[0],), f'{squared_error_batch.shape} != {(out.shape[0],)}'
    return squared_error_batch

def ce(out, targets, reduction='mean'):
    assert out.shape[0] == targets.shape[0], (out.shape, targets.shape)
    assert out.shape[0] > 1
    return F.cross_entropy(out, targets, reduction=reduction)

if __name__ == '__main__':
    torch.manual_seed(0)
    np.random.seed(0)
    args = parser.parse_args()
    args.eps /= 255
    args.stepsize_adv /= 255
    assert not any([isinstance(x, str) and x in ['True', 'False'] for x in args.__dict__.values()]), f'args contains a string that should be a bool: {args}'
    assert args.eval_freq % args.log_freq == 0, 'eval_freq must be a multiple of log_freq'

    if args.devices != '':
        os.environ['CUDA_VISIBLE_DEVICES'] = args.devices

    num_gpus = torch.cuda.device_count()
    if num_gpus > 1:
        print(f'Number of GPUs available: {num_gpus}')
    else:
        print('No multiple GPUs available.')

    random_str = ''.join(random.choices(string.ascii_letters + string.digits, k=5))
    args.finetuned_model_name = f'{args.clip_model_name}_{args.pretrained}_{args.dataset}_{args.loss}_{args.dataset}_{args.experiment_name}_{random_str}'
    args.finetuned_model_name = args.finetuned_model_name.replace('/', '_')
    args.output_dir = os.path.join(args.output_dir, args.finetuned_model_name)
    main(args)
