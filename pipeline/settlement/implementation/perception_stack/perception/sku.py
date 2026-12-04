"""Frozen local DINOv3 LoRA + four-view CLS/valid-patch + Mahalanobis retrieval.
Extracted inference primitives preserve the established numerical preprocessing.
No classifier head, no 59-class MLP, no conversion of distances to probabilities.
"""
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import timm
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF
from safetensors.torch import load_file
from .matcher import SKUMatcher
from .io import sha256
IMAGE_SIZE=256
class LoRALinear(nn.Module):
    """Frozen linear layer plus a trainable low-rank residual."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.weight = nn.Parameter(base.weight.detach().clone(), requires_grad=False)
        self.bias = nn.Parameter(base.bias.detach().clone(), requires_grad=False) if base.bias is not None else None
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=5 ** 0.5)
        self.dropout = nn.Dropout(dropout)
        self.scaling = float(alpha) / rank

    def forward(self, x):
        update = F.linear(F.linear(self.dropout(x), self.lora_a), self.lora_b)
        return F.linear(x, self.weight, self.bias) + self.scaling * update

def inject_lora(model, last_blocks, rank, alpha, dropout):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if not 0 < last_blocks <= len(model.blocks):
        raise ValueError(f"last_blocks must be in [1, {len(model.blocks)}]")
    targets = []
    for index in range(len(model.blocks) - last_blocks, len(model.blocks)):
        old = model.blocks[index].attn.qkv
        if not isinstance(old, nn.Linear):
            raise TypeError(f"unexpected qkv module at block {index}: {type(old)!r}")
        model.blocks[index].attn.qkv = LoRALinear(old, rank, alpha, dropout)
        targets.append(f"blocks.{index}.attn.qkv")
    return targets

def prepare_views(path, image_size):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if image.mode == 'RGBA':
            canvas = Image.new('RGBA', image.size, (255, 255, 255, 255))
            image = Image.alpha_composite(canvas, image).convert('RGB')
        else:
            image = image.convert('RGB')
        width, height = image.size
        cw, ch = max(1, int(width*.88)), max(1, int(height*.88))
        left, top = (width-cw)//2, (height-ch)//2
        crop = image.crop((left, top, left+cw, top+ch))
        views = (image, crop, ImageOps.mirror(image), ImageOps.mirror(crop))
        tensors = []
        for view in views:
            padded = ImageOps.pad(view, (image_size, image_size),
                                  method=Image.Resampling.BICUBIC, color=(255, 255, 255))
            tensors.append(TF.normalize(TF.to_tensor(padded),
                                        mean=(.485, .456, .406), std=(.229, .224, .225)))
        return tensors

def masks(path):
    with Image.open(path) as im:
        w, h = ImageOps.exif_transpose(im).size
    cw, ch = max(1, int(w*.88)), max(1, int(h*.88))
    out = []
    for shape in ((w,h),(cw,ch),(w,h),(cw,ch)):
        im = ImageOps.pad(Image.new("L", shape, 255), (256,256),
                          method=Image.Resampling.BICUBIC, color=0)
        a = np.asarray(im, dtype=np.float32).reshape(16,16,16,16).mean(axis=(1,3))/255
        valid = a.reshape(-1) >= .5
        if not valid.any():
            valid[np.argmax(a)] = True
        out.append(valid)
    return np.stack(out)

def encode_rois(model, paths: list[Path], device: torch.device, batch_size: int) -> np.ndarray:
    """Unchanged four-view CLS + valid Patch Mean feature extraction."""
    features = []
    for start in range(0, len(paths), batch_size):
        batch = paths[start:start + batch_size]
        views = torch.stack([view for path in batch for view in prepare_views(path, IMAGE_SIZE)])
        valid = torch.as_tensor(np.concatenate([masks(path) for path in batch]), device=device)
        with torch.inference_mode():
            tokens = model.forward_features(views.to(device))
            patches = tokens[:, model.num_prefix_tokens:].float()
            if patches.shape[1:] != (256, 384) or valid.shape != patches.shape[:2]:
                raise RuntimeError("Unexpected DINOv3 patch dimensions")
            cls = F.normalize(model.forward_head(tokens).float(), dim=-1)
            patch = F.normalize((patches * valid[:, :, None]).sum(dim=1) /
                                valid.sum(dim=1)[:, None], dim=-1)
            cls = F.normalize(cls.reshape(len(batch), 4, 384).mean(dim=1), dim=-1)
            patch = F.normalize(patch.reshape(len(batch), 4, 384).mean(dim=1), dim=-1)
            joined = F.normalize(torch.cat((cls, patch), dim=1), dim=-1)
        features.append(joined.cpu().numpy())
    return np.concatenate(features)

class SKUEncoder:
    def __init__(self, config, device):
        self.device=torch.device(device)
        cfg=config['lora']
        self.model=timm.create_model('vit_small_patch16_dinov3.lvd1689m',pretrained=False,img_size=256,num_classes=0,global_pool='token')
        self.model.load_state_dict(load_file(str(config['dino_base']),device='cpu'),strict=True)
        inject_lora(self.model,cfg['last_blocks'],cfg['rank'],cfg['alpha'],cfg['dropout'])
        adapter=torch.load(config['lora_adapter'],map_location='cpu',weights_only=True)
        expected={k for k in self.model.state_dict() if 'lora_' in k}
        if set(adapter)!=expected: raise ValueError('LoRA adapter tensor names mismatch')
        self.model.load_state_dict(adapter,strict=False)
        self.model.eval().to(self.device)
        self.matcher=SKUMatcher.load(config['sku_metric'])
        if self.matcher.metadata.get('adapter_sha256')!=sha256(config['lora_adapter']):
            raise ValueError('SKU metric was fitted with a different LoRA adapter')
        if self.matcher.metadata.get('feature_stage')!='tta4_cls_patch':
            raise ValueError('SKU metric feature stage mismatch')
        if self.matcher.metadata.get('weights_sha256') and self.matcher.metadata['weights_sha256']!=sha256(config['dino_base']):
            raise ValueError('DINO base weights mismatch')

    def encode_match(self,paths,batch_size,min_score,min_margin):
        if not paths: return [],np.empty((0,768),dtype=np.float32)
        features=encode_rois(self.model,paths,self.device,batch_size)
        ranked=self.matcher.predict(features,top_k=min(2,len(self.matcher.codes)),metric='mahalanobis')
        results=[]
        for i in range(len(paths)):
            score=float(ranked['scores'][i,0]); margin=float(ranked['margin'][i])
            accepted=score>=min_score and margin>=min_margin
            code=str(ranked['skus'][i,0])
            results.append(dict(sku_raw_top1=code,sku_raw_score=score,sku_margin=margin,
                sku_top1=code if accepted else None,sku_status='matched' if accepted else 'low_similarity',
                sku_min_score=min_score,sku_min_margin=min_margin,sku_score_type='negative_squared_mahalanobis'))
        return results,features
