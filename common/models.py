"""Model zoo. Every model exposes the same interface:

    LAYERS                      tracked layers, shallow -> deep
    forward(x) -> logits
    forward_features(x) -> (logits, {layer: [B, D] feature})   one pass, all tracked layers
    layer_of(param_name) -> layer tag ('classifier' for the head, None if untracked)
    head -> nn.Linear producing the logits

Custom models avoid data-dependent Python control flow so that torch.func.vmap can compute
per-sample gradients (Eq. 2 of the paper). The MoE layer is written in a dense-gated form that
is numerically identical to sparse top-k routing (unselected experts get gate weight 0, so their
outputs and gradients are exactly 0 for that sample).

Feature convention (identical to the original scripts): intermediate conv layers are spatially
averaged; the deepest layer is the globally pooled vector the head sees; transformer layers use
the CLS token (timm ViT) or the token mean (HybridNet attention blocks).
"""
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F


def _top(name):
    return name.split(".")[0]


class TrackedModel(nn.Module):
    LAYERS = []

    def layer_of(self, pname):
        t = _top(pname)
        if t == "classifier":
            return "classifier"
        return t if t in self.LAYERS else None

    @property
    def head(self):
        return self.classifier

    def forward(self, x):
        return self.forward_features(x)[0]


# --------------------------------------------------------------------------- LayeredNet / SkipNet
class ConvBlock(nn.Module):
    """Conv-BN-ReLU (optionally twice) -> optional residual add -> pool.
    residual_alpha = 0 builds no skip path at all (exactly the plain LayeredNet block)."""

    def __init__(self, cin, cout, pool, double=False, residual_alpha=0.0, skip_type="projection"):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.double = double
        if double:
            self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(cout)
        # skip_type: 'projection'     1x1 conv + BN shortcut, built only when alpha > 0 (original dial)
        #            'projection_all' same shortcut built at every alpha (alpha = 0 multiplies it by 0), so the
        #                             parameter count is identical across the dial
        #            'identity'       parameter-free: zero-pad the extra channels (ResNet "option A")
        self.alpha, self.skip_type, self.cin, self.cout = float(residual_alpha), skip_type, cin, cout
        if skip_type == "identity":
            if cout < cin:
                raise ValueError("identity skip needs cout >= cin")
        elif self.alpha > 0 or skip_type == "projection_all":
            self.skip = (nn.Identity() if cin == cout else
                         nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout)))
        self.pool = pool  # 'max' | 'avg1' | 'none'

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        if self.double:
            h = F.relu(self.bn2(self.conv2(h)))
        if self.skip_type == "identity":
            if self.alpha > 0:
                h = h + self.alpha * F.pad(x, (0, 0, 0, 0, 0, self.cout - self.cin))
        elif self.alpha > 0 or self.skip_type == "projection_all":
            h = h + self.alpha * self.skip(x)
        if self.pool == "max":
            h = F.max_pool2d(h, 2)
        elif self.pool == "avg1":
            h = F.adaptive_avg_pool2d(h, 1)
        return h


class LayeredNet(TrackedModel):
    """Plain CNN of the paper (four Conv-BN-ReLU-MaxPool blocks, no skips) with ablation knobs:
    width multiplier, depth 4 or 6, double conv per block, and residual_alpha (SkipNet dial)."""

    def __init__(self, n_out=10, width=1.0, depth=4, double=False, residual_alpha=0.0, in_ch=3,
                 skip_type="projection"):
        super().__init__()
        if depth == 4:
            chans, pools = [32, 64, 128, 256], ["max", "max", "max", "avg1"]
        elif depth == 6:
            chans, pools = [32, 64, 64, 128, 128, 256], ["max", "max", "none", "max", "none", "avg1"]
        else:
            raise ValueError("depth must be 4 or 6")
        chans = [max(4, int(round(c * width))) for c in chans]
        self.LAYERS = [f"block{i}" for i in range(depth)]
        cin = in_ch
        for i, (c, p) in enumerate(zip(chans, pools)):
            setattr(self, f"block{i}", ConvBlock(cin, c, p, double, residual_alpha, skip_type))
            cin = c
        self.classifier = nn.Linear(cin, n_out)

    def forward_features(self, x):
        feats = OrderedDict()
        for i, l in enumerate(self.LAYERS):
            x = getattr(self, l)(x)
            feats[l] = x.flatten(1) if i == len(self.LAYERS) - 1 else x.mean(dim=(2, 3))
        return self.classifier(feats[self.LAYERS[-1]]), feats


# --------------------------------------------------------------------------- HybridNet
class Attention(nn.Module):
    """Multi-head self-attention written with plain ops (vmap-safe)."""

    def __init__(self, d, heads, drop=0.0):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-2, -1)) * self.dh ** -0.5
        a = self.drop(a.softmax(-1))
        return self.proj((a @ v).transpose(1, 2).reshape(B, N, D))


class TransformerBlock(nn.Module):
    def __init__(self, d, heads, drop=0.1, mlp=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = Attention(d, heads, drop)
        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d * mlp), nn.GELU(), nn.Dropout(drop), nn.Linear(d * mlp, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = x + self.drop(self.attn(self.norm1(x)))
        return x + self.drop(self.mlp(self.norm2(x)))


class HybridNet(TrackedModel):
    """Three double-conv blocks (no skips) then two residual attention blocks on the 4x4 tokens
    (same layout as the original hybrid experiments)."""
    LAYERS = ["conv0", "conv1", "conv2", "attn0", "attn1"]
    CONV_LAYERS = ["conv0", "conv1", "conv2"]

    def __init__(self, n_out=10, drop=0.1):
        super().__init__()
        self.conv0 = ConvBlock(3, 32, "max", double=True)
        self.conv1 = ConvBlock(32, 64, "max", double=True)
        self.conv2 = ConvBlock(64, 128, "max", double=True)
        self.attn0 = TransformerBlock(128, 4, drop)
        self.attn1 = TransformerBlock(128, 4, drop)
        self.classifier = nn.Linear(128, n_out)

    def forward_features(self, x):
        f = OrderedDict()
        x = self.conv0(x); f["conv0"] = x.mean(dim=(2, 3))
        x = self.conv1(x); f["conv1"] = x.mean(dim=(2, 3))
        x = self.conv2(x); f["conv2"] = x.mean(dim=(2, 3))
        t = x.flatten(2).transpose(1, 2)
        t = self.attn0(t); f["attn0"] = t.mean(1)
        t = self.attn1(t); f["attn1"] = t.mean(1)
        return self.classifier(f["attn1"]), f


# --------------------------------------------------------------------------- ResNet-18 (CIFAR)
class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.skip = nn.Sequential()
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))) + self.skip(x))


class ResNet18CIFAR(TrackedModel):
    LAYERS = ["stem", "layer1", "layer2", "layer3", "layer4"]

    def __init__(self, n_out=100):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU())
        self.layer1 = self._stage(64, 64, 1)
        self.layer2 = self._stage(64, 128, 2)
        self.layer3 = self._stage(128, 256, 2)
        self.layer4 = self._stage(256, 512, 2)
        self.classifier = nn.Linear(512, n_out)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01); nn.init.zeros_(m.bias)

    @staticmethod
    def _stage(cin, cout, stride):
        return nn.Sequential(BasicBlock(cin, cout, stride), BasicBlock(cout, cout))

    def forward_features(self, x):
        f = OrderedDict()
        x = self.stem(x); f["stem"] = x.mean(dim=(2, 3))
        x = self.layer1(x); f["layer1"] = x.mean(dim=(2, 3))
        x = self.layer2(x); f["layer2"] = x.mean(dim=(2, 3))
        x = self.layer3(x); f["layer3"] = x.mean(dim=(2, 3))
        x = self.layer4(x); f["layer4"] = x.mean(dim=(2, 3))
        return self.classifier(f["layer4"]), f


# --------------------------------------------------------------------------- Tiny ViT (from scratch)
class TinyViT(TrackedModel):
    """Small ViT trained from scratch on CIFAR (patch 4, dim 192, 3 heads). Replaces the missing
    script behind the paper's 'four-block ViT, rho(GDC, depth) ~ -0.25' claim."""

    def __init__(self, n_out=10, depth=4, dim=192, heads=3, patch=4, img=32, drop=0.0):
        super().__init__()
        self.LAYERS = ["embed"] + [f"block{i}" for i in range(depth)]
        self.embed = nn.ModuleDict(dict(
            proj=nn.Conv2d(3, dim, patch, patch)))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, (img // patch) ** 2 + 1, dim) * 0.02)
        for i in range(depth):
            setattr(self, f"block{i}", TransformerBlock(dim, heads, drop))
        self.norm = nn.LayerNorm(dim)
        self.classifier = nn.Linear(dim, n_out)
        self.depth = depth

    def layer_of(self, pname):
        t = _top(pname)
        if t in ("cls_token", "pos_embed", "embed"):
            return "embed"
        if t in ("norm", "classifier"):
            return "classifier"
        return t if t in self.LAYERS else None

    def forward_features(self, x):
        f = OrderedDict()
        t = self.embed["proj"](x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls_token.expand(t.shape[0], -1, -1), t], 1) + self.pos_embed
        f["embed"] = t[:, 0]
        for i in range(self.depth):
            t = getattr(self, f"block{i}")(t)
            f[f"block{i}"] = t[:, 0]
        out = self.norm(t[:, 0])
        f[f"block{self.depth - 1}"] = out
        return self.classifier(out), f


# --------------------------------------------------------------------------- MoE
class MoELayer(nn.Module):
    """Top-k MoE with dense gating (vmap-safe, identical to sparse routing).
    reg: 'none' (collapse allowed) | 'entropy' (maximise router entropy, weight=strength)
         | 'switch' (Switch-Transformer load-balancing loss, weight=strength)."""

    def __init__(self, d, n_experts=4, top_k=2, hidden=256, reg="none", strength=0.0):
        super().__init__()
        self.E, self.k, self.reg, self.strength = n_experts, top_k, reg, float(strength)
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))
                                      for _ in range(n_experts)])
        self.record = True
        self.last_reg_loss = None
        self.last_topi = None

    def forward(self, x):
        probs = self.router(x).softmax(-1)
        topv, topi = probs.topk(self.k, -1)
        w = topv / topv.sum(-1, keepdim=True)
        gate = torch.zeros_like(probs).scatter(1, topi, w)
        out = sum(gate[:, e:e + 1] * self.experts[e](x) for e in range(self.E))
        if self.record:  # never during vmap (would leak batched tensors into module state)
            self.last_topi = topi.detach()
            if self.reg == "entropy":
                H = -(probs * (probs + 1e-10).log()).sum(-1)
                self.last_reg_loss = -self.strength * H.mean()
            elif self.reg == "switch":
                f = torch.zeros_like(probs).scatter(1, topi, 1.0).mean(0)
                self.last_reg_loss = self.strength * self.E * (f * probs.mean(0)).sum()
            else:
                self.last_reg_loss = probs.sum() * 0.0
        return out


class MoENet(TrackedModel):
    def __init__(self, n_out=10, n_experts=4, top_k=2, reg="none", strength=0.0, hidden=256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(4))
        d = 64 * 16
        self.moe1 = MoELayer(d, n_experts, top_k, hidden, reg, strength)
        self.moe2 = MoELayer(d, n_experts, top_k, hidden, reg, strength)
        self.classifier = nn.Linear(d, n_out)
        self.E = n_experts
        self.EXPERTS = [f"moe{m}_expert{e}" for m in (1, 2) for e in range(n_experts)]
        self.LAYERS = ["stem"] + self.EXPERTS

    def set_record(self, flag: bool):
        self.moe1.record = flag
        self.moe2.record = flag

    def layer_of(self, pname):
        p = pname.split(".")
        if p[0] in ("moe1", "moe2") and p[1] == "experts":
            return f"{p[0]}_expert{p[2]}"
        if p[0] in ("moe1", "moe2"):
            return None  # routers: untracked, trained at base lr
        if p[0] == "classifier":
            return "classifier"
        return "stem" if p[0] == "stem" else None

    def reg_loss(self):
        return self.moe1.last_reg_loss + self.moe2.last_reg_loss

    def forward_features(self, x):
        f = OrderedDict()
        h = self.stem(x).flatten(1); f["stem"] = h
        h = self.moe1(h) + h; f["moe1"] = h
        h = self.moe2(h) + h; f["moe2"] = h
        return self.classifier(h), f


# --------------------------------------------------------------------------- pretrained wrappers
class TimmViT(TrackedModel):
    """timm ViT with per-block CLS features (final norm applied, as in the original script)."""

    def __init__(self, n_out, model_name="vit_small_patch16_224", pretrained=True, tracked=(0, 3, 6, 9, 11),
                 **timm_kw):
        super().__init__()
        import timm
        self.vit = timm.create_model(model_name, pretrained=pretrained, num_classes=n_out, **timm_kw)
        tracked = [i for i in tracked if i < len(self.vit.blocks)]
        self.tracked = list(tracked)
        self.LAYERS = ["embed"] + [f"block{i}" for i in self.tracked]

    @property
    def head(self):
        return self.vit.head

    def layer_of(self, pname):
        p = pname.split(".")
        if p[0] != "vit":
            return None
        if p[1] in ("patch_embed", "cls_token", "pos_embed", "reg_token"):
            return "embed"
        if p[1] == "blocks":
            tag = f"block{p[2]}"
            return tag if tag in self.LAYERS else "untracked_block"
        if p[1] in ("head", "norm", "fc_norm", "head_drop"):
            return "classifier"
        return None

    def forward_features(self, x):
        v = self.vit
        f = OrderedDict()
        t = v.patch_embed(x)
        t = v._pos_embed(t)
        t = v.patch_drop(t)
        t = v.norm_pre(t)
        f["embed"] = t[:, 0]
        for i, blk in enumerate(v.blocks):
            t = blk(t)
            if i in self.tracked:
                f[f"block{i}"] = v.norm(t)[:, 0]
        t = v.norm(t)
        logits = v.forward_head(t)
        return logits, f


class TorchvisionResNet50(TrackedModel):
    LAYERS = ["layer1", "layer2", "layer3", "layer4"]

    def __init__(self, weights="IMAGENET1K_V2"):
        super().__init__()
        import torchvision
        w = None if weights in (None, "none") else getattr(torchvision.models.ResNet50_Weights, weights)
        self.net = torchvision.models.resnet50(weights=w)

    @property
    def head(self):
        return self.net.fc

    def forward_features(self, x):
        n = self.net
        f = OrderedDict()
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        for l in self.LAYERS:
            x = getattr(n, l)(x)
            f[l] = x.mean(dim=(2, 3))
        return n.fc(f["layer4"]), f


# --------------------------------------------------------------------------- factory
def build_model(arch: str, n_out: int, **kw) -> TrackedModel:
    arch = arch.lower()
    if arch == "layered":
        return LayeredNet(n_out, **kw)
    if arch == "hybrid":
        return HybridNet(n_out, **kw)
    if arch == "resnet18":
        return ResNet18CIFAR(n_out)
    if arch == "tinyvit":
        return TinyViT(n_out, **kw)
    if arch == "moe":
        return MoENet(n_out, **kw)
    if arch == "vit_small":
        return TimmViT(n_out, **kw)
    raise ValueError(arch)


def param_groups_by_layer(model: TrackedModel):
    """{layer tag: [params]}; untracked parameters go under 'other'."""
    groups = OrderedDict()
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        tag = model.layer_of(n) or "other"
        groups.setdefault(tag, []).append(p)
    return groups


# --------------------------------------------------------------------------- separate task heads
class SplitHead(nn.Module):
    """One Linear per task; logits are concatenated so all slicing code is unchanged.
    Heads other than `active` are evaluated detached, i.e. they are NOT in the autograd graph
    (as with a per-task head that is simply not used in the loss), so their .grad stays None
    when the optimiser zeroes with set_to_none=True. active=None puts every head in the graph."""

    def __init__(self, sizes, d):
        super().__init__()
        self.heads = nn.ModuleList([nn.Linear(d, n) for n in sizes])
        self.active = None

    def forward(self, f):
        outs = []
        for i, h in enumerate(self.heads):
            o = h(f)
            outs.append(o if self.active is None or i == self.active else o.detach())
        return torch.cat(outs, 1)


def to_separate_heads(model, sizes):
    """Replace model.classifier (a shared Linear) by an equivalent SplitHead with the same rows."""
    W, b = model.classifier.weight.data, model.classifier.bias.data
    sh = SplitHead(sizes, W.shape[1]).to(W.device)
    start = 0
    for h, n in zip(sh.heads, sizes):
        h.weight.data.copy_(W[start:start + n])
        h.bias.data.copy_(b[start:start + n])
        start += n
    model.classifier = sh
    return model
