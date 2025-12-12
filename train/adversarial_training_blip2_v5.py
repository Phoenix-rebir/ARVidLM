# cd /desay120T/ct/dev/uids1103/data/tandy/RobustVLM
'''
CUDA_VISIBLE_DEVICES=0 /desay120T/ct/dev/uids1103/data/tandy/myenv/bin/torchrun --nproc_per_node=1 -m train.adversarial_training_blip2_v4 \
 --clip_model_name "ViT-g-14" \
 --pretrained "openai" \
 --dataset "imagenet" \
 --template "std" \
 --imagenet_root "/desay200T/ct/train_bundles/3rd_party/lyc_mllm/dataset/imagenet" \
 --output_normalize True \
 --start_step 0 \
 --optimizer_state "" \
 --steps 20000 \
 --warmup 500 \
 --batch_size 64 \
 --loss "l2" \
 --loss_clean "none" \
 --clean_weight 0.0 \
 --trades False \
 --opt "adamw" \
 --momentum_sgd 0.9 \
 --lr 5e-4 \
 --wd 1e-4 \
 --attack "pgd" \
 --inner_loss "l2" \
 --norm "linf" \
 --eps 4 \
 --iterations_adv 10 \
 --stepsize_adv 1.0 \
 --wandb False \
 --experiment_name "FARE4" \
 --overwrite False \
 --log_freq 10 \
 --eval_freq 10 \
 --output_dir "/desay120T/ct/dev/uids1103/data/tandy/RobustVLM/outputdir/finetuned_malmm_visual_on_imagenet_data1001_adv" \
 --save_checkpoints True
'''

'''
cd /desay120T/ct/dev/uids1103/data/tandy/RobustVLM && CUDA_VISIBLE_DEVICES=0 /desay120T/ct/dev/uids1103/data/tandy/myenv/bin/python train/adversarial_training_blip2_v4.py  --clip_model_name "ViT-g-14"  --pretrained "openai"  --dataset "imagenet"  --template "std"  --imagenet_root "/desay200T/ct/train_bundles/3rd_party/lyc_mllm/dataset/imagenet"  --output_normalize True  --start_step 0  --optimizer_state ""  --steps 20000  --warmup 500  --batch_size 64  --loss "l2"  --loss_clean "none"  --clean_weight 0.0  --trades False  --opt "adamw"  --momentum_sgd 0.9  --lr 5e-4  --wd 1e-4  --attack "pgd"  --inner_loss "l2"  --norm "linf"  --eps 4  --iterations_adv 10  --stepsize_adv 1.0  --wandb False  --experiment_name "FARE4"  --overwrite False  --log_freq 10  --eval_freq 10  --output_dir "/desay120T/ct/dev/uids1103/data/tandy/RobustVLM/outputdir/finetuned_malmm_visual_on_imagenet_data1001_adv3"  --save_checkpoints True

'''
import sys, pathlib, subprocess
print("Python 可执行文件:", sys.executable)


import sys
import os
# os.environ['CUDA_VISIBLE_DEVICES'] = "3"
project_root_train_script = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root_train_script not in sys.path:
    sys.path.append(project_root_train_script)

import os, sys
sys.path.append(os.getcwd())
from train.datasets import COCOFlickrDataset, ImageNetDataset
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(project_root)
# from CLIP_eval.eval_utils import load_clip_model

sys.path.append("open_flamingo")
import os
import shutil
import time
import string
import random

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
# from training.scheduler import cosine_lr
from CLIP_benchmark.clip_benchmark.metrics.linear_probe import cosine_lr
from torchvision import transforms
from open_flamingo.eval.classification_utils import IMAGENET_1K_CLASS_ID_TO_LABEL

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(project_root)
from train.pgd_train import pgd
from train.apgd_train import apgd_train as apgd
# import wandb
from train.utils import init_wandb, AverageMeter
from train.sam_data import SamData
from open_flamingo.eval.models.utils import unwrap_model
from train.utils import str2bool

# import lavis
from lavis.models import load_model_and_preprocess

import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--clip_model_name', type=str, default="ViT-g-14", help='ViT-L/14, ViT-B-32')
parser.add_argument('--pretrained', type=str, default="openai")
parser.add_argument('--dataset', type=str, default='imagenet')
parser.add_argument('--template', type=str, default='std')
parser.add_argument('--imagenet_root', type=str, default='/desay200T/ct/train_bundles/3rd_party/lyc_mllm/dataset/imagenet', help='Imagenet dataset root directory')
# parser.add_argument('--output_normalize', type=str2bool, default=False, help='Whether the embedding is normalized')
parser.add_argument('--output_normalize', type=str2bool, default=True, help='Whether the embedding is normalized')
parser.add_argument('--start_step', type=int, default=0, help='Start step for training')
parser.add_argument('--optimizer_state', type=str, default='', help='Optimizer state file path')
parser.add_argument('--steps', type=int, default=20000, help='Number of training steps')
# parser.add_argument('--warmup', type=int, default=1200, help='Warmup steps')
parser.add_argument('--warmup', type=int, default=500, help='Warmup steps')
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--loss', type=str, default='l2', help='ce, l2')
parser.add_argument('--loss_clean', type=str, default='none', help='ce, l2')
parser.add_argument('--clean_weight', type=float, default=0., help='Weight for clean loss')
parser.add_argument('--trades', type=str2bool, default=False, help='Use TRADES')
parser.add_argument('--opt', type=str, default='adamw', help='Optimizer type; sgd, adamw')
parser.add_argument('--momentum_sgd', type=float, default=0.9, help='Momentum for SGD optimizer')
parser.add_argument('--lr', type=float, default=5e-4, help='Learning rate')
# parser.add_argument('--lr', type=float, default=1e-5, help='Learning rate')
parser.add_argument('--wd', type=float, default=1e-4, help='Weight decay')
parser.add_argument('--attack', type=str, default='pgd', help='Adversarial attack type')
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
parser.add_argument('--output_dir', type=str, default="/desay120T/ct/dev/uids1103/data/tandy/RobustVLM/outputdir/finetuned_malmm_visual_on_imagenet_data0930", help='Output directory')
parser.add_argument('--save_checkpoints', type=str2bool, default=True, help='Save 10 training checkpoints')
parser.add_argument('--devices', type=str, default='0', help='Device IDs for CUDA')

# ckpt_dir = "/desay120T/ct/dev/uids1103/data/tandy/RobustVLM/outputdir/finetuned_malmm_visual_on_imagenet_data0803/ViT-g-14_openai_imagenet_ce_imagenet_FARE4_La44f/checkpoints"
#     checkpoints = [
#         "step_2000.pt",
#         "fallback_3400.pt",
#     ]

def main(args):
    # setup wandb
    # if args.wandb:
    #     init_wandb(
    #         project_name='clip-finetune',
    #         model_name=args.finetuned_model_name,
    #         config=vars(args)
    #     )
    # else:
    #     wandb.init(mode='disabled')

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
    # get models
    # model_orig, _, image_processor = open_clip.create_model_and_transforms(
    #     args.clip_model_name, pretrained='openai'
    # )
    #投影层保证后续的矩阵运算
    projection = torch.nn.Linear(1408, 4096).to('cuda')
    #这里我们没有加载原先clip对应的vit-g，而是直接加载了blip2_vicuna_instruct的模型
    model_orig, image_processor, _ = load_model_and_preprocess(name="blip2_vicuna_instruct_v2", model_type="vicuna7b", is_eval=True, device="cpu")
    
    if args.optimizer_state != '':
        assert args.start_step > 0
        assert str(args.start_step) in args.optimizer_state
        assert args.pretrained in ['', 'none']
        args.pretrained = args.optimizer_state.replace('_opt', '')
    #这里又加载了一遍，但没有加载image_processor，应该是要后续和orig进行相应处理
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
    embed_tokens = model_orig.llm_model.get_input_embeddings().to('cuda')

    # 如果 tokenizer 没有 pad_token，使用 eos_token 代替
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # 获取嵌入层
    embed_tokens = model_orig.llm_model.get_input_embeddings() # nn.Embedding

    embedding_list = []
    texts = [template.format(label) for label in IMAGENET_1K_CLASS_ID_TO_LABEL.values()]
    batch_size = 32

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            encoded = tokenizer(batch_texts, return_tensors='pt', padding=True, truncation=True).to('cuda')
            input_ids = encoded['input_ids']
            attention_mask = encoded['attention_mask'].unsqueeze(-1)

            embeddings = embed_tokens(input_ids)    # [B, T, D]
            sum_embeddings = (embeddings * attention_mask).sum(dim=1)
            sum_mask = attention_mask.sum(dim=1).clamp(min=1e-9)
            pooled = sum_embeddings / sum_mask  # [B, D]
            pooled = F.normalize(pooled, dim=-1)

            embedding_list.append(pooled.cpu())


            # query_tokens = model_orig.query_tokens.expand(batch_size, -1, -1)
            # text_Qformer = model_orig.tokenizer(
            #     batch_texts,
            #     padding='longest',
            #     truncation=True,
            #     max_length=model_orig.max_txt_len,
            #     return_tensors="pt",
            # ).to(model_orig.device)
            # query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(model_orig.device)
            # Qformer_atts = torch.cat([query_atts, text_Qformer.attention_mask],dim=1).to(model_orig.device)
            # query_output = model_orig.Qformer.bert.to(model_orig.device)(
            #     text_Qformer.input_ids,
            #     attention_mask=Qformer_atts,
            #     query_embeds=query_tokens,
            #     return_dict=True,
            # )
    path = r"/desay120T/ct/dev/uids1103/data/tandy/RobustVLM/fallback_100.pt"
    state_dict = torch.load(path, map_location="cpu") 

    embedding_text_labels_norm = torch.cat(embedding_list, dim=0).T.to('cuda') # [D, 1000]

    model_orig.cpu()
    model_orig = ClipVisionModel(model=model_orig.visual_encoder, args=args, normalize=normalize)
    incompatible_keys = model_orig.load_state_dict(state_dict, strict=False)
    print("Missing keys:", incompatible_keys.missing_keys)
    print("Unexpected keys:", incompatible_keys.unexpected_keys)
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

    # set optimizer (all params have requires_grad=True)
    params = unwrap_model(model).model.parameters()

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
            projection=projection
        )
        print(f'Epoch {epoch} done.')
        epoch += 1

    # save final model
    torch.save(unwrap_model(model).model.state_dict(), f'{args.output_dir}/checkpoints/final.pt')
    torch.save(optimizer.state_dict(), f'{args.output_dir}/checkpoints/final_opt.pt')

    if args.output_dir.endswith('_temp'):
        # rename temp dir to final dir
        os.rename(args.output_dir, args.output_dir[:-5])

# class ClipVisionModel(torch.nn.Module):
#     def __init__(self, model, args, normalize):
#         super().__init__()
#         self.model = model
#         self.args = args
#         self.normalize = normalize

#     def forward(self, vision, output_normalize,projection = None):
#         embedding = self.model(self.normalize(vision))
#         embedding = projection(embedding)  # 映射到 4096    
#         if output_normalize:
#             embedding = F.normalize(embedding, dim=-1)
#         return embedding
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
        embedding_text_labels_norm, args, epoch, dataloader_eval=None, projection=None
):

    # 冻结 model_orig 的所有参数
    model_orig.eval()
    for param in model_orig.parameters():
        param.requires_grad = False

    for param in list(model.parameters())[-2:]:
        param.requires_grad = True
    print("Trainable parameters:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"{name}: {param.shape}")
    model.train()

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
            # embedding_orig = projection(embedding_orig)  # 映射到 4096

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
            # print(data_adv)
        elif args.attack == 'apgd':
            # apgd currently always applies output normalization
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
        # embedding_clean = projection(embedding_clean)  # 映射到 4096


        if args.clean_weight > 0.:
            loss_clean = compute_loss(
                loss_str=args.loss_clean, embedding=embedding_clean, targets=targets,
                embedding_orig=embedding_orig, logit_scale=100., embedding_text_labels_norm=None
                )
        else:
            # loss_clean = 0.
            loss_clean = torch.tensor(0.0, device=embedding_clean.device, requires_grad=True)
        # compute adversarial embedding
        # note that we do not normalize the embedding here, as we want to compute the cosine similarity 
        # print("data_adv",data_adv.shape)
        embedding_adv = model(data_adv, output_normalize=args.output_normalize)
        # print("embedding_adv",embedding_adv.shape) 
        # embedding_adv = projection(embedding_adv)  # 同样映射到 4096

        del data, data_adv

        if args.trades:
            embedding_clean_no_grad = embedding_clean.detach().clone()
            embedding_orig.cpu()

        loss = compute_loss(
            loss_str=args.loss, embedding=embedding_adv, targets=targets,
            embedding_orig=embedding_orig if not args.trades else embedding_clean_no_grad,
            logit_scale=100., embedding_text_labels_norm=embedding_text_labels_norm
            )
        loss_total = args.clean_weight * loss_clean + (1 - args.clean_weight) * loss
        loss_total.backward()
        optimizer.step()
        optimizer.zero_grad()
        step_total += 1
        scheduler(step_total)
        


        with torch.no_grad():
            # only for logging
            embedding_orig.cuda()
            cos_sim_clean = F.cosine_similarity(embedding_clean, embedding_orig, dim=1).mean()
            cos_sim = F.cosine_similarity(embedding_adv, embedding_orig, dim=1).mean()
            if is_classification:
                logits_adv = embedding_adv @ embedding_text_labels_norm   #  mat1 and mat2 shapes cannot be multiplied (4112x1408 and 4096x1000)
                # print(logits_adv)
                # print(targets)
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

        # _acc = True
        _acc = False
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
                
            if (step_total-1) % args.eval_freq == 5:
                # we compute acc and racc (against supervised apgd) on validation data
                model.eval()
                data_eval, targets_eval = next(iter(dataloader_eval))
                data_eval, targets_eval = data_eval.cuda(), targets_eval.cuda()
                loss_eval_wrapper = ComputeLossWrapper(
                    embedding_orig=None, embedding_text_labels_norm=embedding_text_labels_norm,
                    reduction='none', loss='ce', logit_scale=100.
                    )
                # x_unnormalized,y_targets原来是x,y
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
                    embedding_adv_eval_norm = model(data_eval_adv, output_normalize=True)  # we set output_normalize to True
                    logits_eval_adv = embedding_adv_eval_norm #@ embedding_text_labels_norm
                    racc_eval = compute_acc(logits_eval_adv, targets_eval)
                    embedding_eval_norm = model(data_eval, output_normalize=True)
                    logits_eval = embedding_eval_norm #@ embedding_text_labels_norm
                    acc_eval = compute_acc(logits_eval, targets_eval)
                    # note we compute the cosine sim between clean and adv embedding,
                    # not between orig and adv embedding as for training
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
                # compute expected average epoch time in hours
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
            # save model and optimizer state_dict
            torch.save(unwrap_model(model).model.state_dict(), f'{args.output_dir}/checkpoints/step_{step_total}.pt')
            torch.save(optimizer.state_dict(), f'{args.output_dir}/checkpoints/step_{step_total}_opt.pt')
        # every 200 steps, save a fallback model, which gets overwritten
        if step_total % 200 == 0:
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
    # print("logits shape:", logits.shape)
    # print("targets shape:", targets.shape)
    # logits shape: torch.Size([64, 257, 1000])
    # targets shape: torch.Size([64])
#     data_adv torch.Size([64, 3, 224, 224])
# embedding_adv torch.Size([64, 257, 1408])
# logits shape: torch.Size([64, 257, 1000])
# targets shape: torch.Size([64])
    # logits_cls = logits[:, 0, :] # [B, C]
    # preds_clean = logits_cls.max(dim=1)[1].detach()
    # test1 = (preds_clean == targets).sum().item()
    # # acc = (preds_clean.eq(targets).sum() / targets.shape[0]).item() * 100
    # print("aaaa", (preds_clean == targets).sum().item())
    # print("bbbb", targets.size(0))
    # acc = (preds_clean == targets).sum().item() / targets.size(0) * 100
    # return acc
    # """
    # logits: [B, seq_len, vocab_size]  模型输出
    # targets: [B, seq_len]             ground truth tokens
    # tokenizer: 词表，用于解码成字符串
    # """
    # from transformers import AutoTokenizer
    # import torch.nn.functional as F

    # # # 设置模板
    # # if args.template == 'std':
    # #     template = 'This is a photo of a {}.'
    # # elif args.template == 'blurry':
    # #     template = 'This is a blurry photo of a {}.'
    # # else:
    # #     raise ValueError(f'Unknown template: {args.template}')

    # # print(f'template: {template}')

    # # 加载 Vicuna tokenizer
    # tokenizer = AutoTokenizer.from_pretrained("./vicuna-7b", use_fast=False)
    # # 取预测 token id
    # preds = logits.argmax(dim=-1)  # [B, seq_len]

    # # 转换成文本
    # pred_texts = [tokenizer.decode(p, skip_special_tokens=True) for p in preds]
    # target_texts = [tokenizer.decode(t, skip_special_tokens=True) for t in targets]

    # # 简单计算：完全匹配的比例（EM, exact match）
    # correct = sum(p.strip() == t.strip() for p, t in zip(pred_texts, target_texts))
    # acc = correct / len(target_texts) * 100
    # return acc
    # logits: [B, num_classes]
    # targets: [B]
    # 如果 logits 是三维，先池化为二维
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
        # embedding 已经 projection 过了，不要再 projection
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
    # squared l2 - it does not divide by the latent dimension
    # should have shape (batch_size, embedding_size)
    assert out.shape == targets.shape, f'{out.shape} != {targets.shape}'
    assert out.shape[0] > 1
    # Compute the element-wise squared error
    squared_error_batch = F.mse_loss(out, targets, reduction='none')
    if reduction == 'mean':
        squared_error_batch = torch.mean(squared_error_batch.sum(dim=1))
    else:
        squared_error_batch = squared_error_batch.sum(dim=1)
        assert squared_error_batch.shape == (out.shape[0],), f'{squared_error_batch.shape} != {(out.shape[0],)}'
    return squared_error_batch

def ce(out, targets, reduction='mean'):
    # out = logits
    assert out.shape[0] == targets.shape[0], (out.shape, targets.shape)
    assert out.shape[0] > 1

    return F.cross_entropy(out, targets, reduction=reduction)

if __name__ == '__main__':
    # set seeds
    torch.manual_seed(0)
    np.random.seed(0)

    # Parse command-line arguments
    args = parser.parse_args()
    args.eps /= 255
    args.stepsize_adv /= 255
    # make sure there is no string in args that should be a bool
    assert not any([isinstance(x, str) and x in ['True', 'False'] for x in args.__dict__.values()]), f'args contains a string that should be a bool: {args}'
    assert args.eval_freq % args.log_freq == 0, 'eval_freq must be a multiple of log_freq'

    # if args.devices != '':
    #     # set cuda visible devices
    #     os.environ['CUDA_VISIBLE_DEVICES'] = args.devices

    num_gpus = torch.cuda.device_count()
    if num_gpus > 1:
        print(f'Number of GPUs available: {num_gpus}')
    else:
        print('No multiple GPUs available.')

    # set model name and output dir
    random_str = ''.join(random.choices(string.ascii_letters + string.digits, k=5))
    args.finetuned_model_name = f'{args.clip_model_name}_{args.pretrained}_{args.dataset}_{args.loss}_{args.dataset}_{args.experiment_name}_{random_str}'
    args.finetuned_model_name = args.finetuned_model_name.replace('/', '_')
    args.output_dir = os.path.join(args.output_dir, args.finetuned_model_name)
    # run
    main(args)