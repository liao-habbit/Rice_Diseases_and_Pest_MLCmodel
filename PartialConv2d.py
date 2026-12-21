import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class MaskState:
    mask = None

def mask_at(size):
    return F.adaptive_max_pool2d(MaskState.mask, size)

class PartialConv2d(nn.Conv2d):
    def forward(self, x):
        if MaskState.mask is None:
            return super().forward(x)
        kh, kw = self.kernel_size
        m_in = mask_at(x.shape[-2:]).to(x.dtype)
        with torch.no_grad():
            ones = torch.ones(1, 1, kh, kw, device=x.device, dtype=x.dtype)
            msum = F.conv2d(m_in, ones, None, self.stride, self.padding, self.dilation)
            scale = (kh * kw) / msum.clamp(min=1)
            scale = scale * (msum > 0)
        out = F.conv2d(x * m_in, self.weight, None, self.stride,
                       self.padding, self.dilation, self.groups) * scale
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1, 1)
        return out * mask_at(out.shape[-2:]).to(out.dtype)

def nchw_hook(m, inp, out):
    if MaskState.mask is None: return out
    return out * mask_at(out.shape[-2:]).to(out.dtype)

def nhwc_hook(m, inp, out):
    if MaskState.mask is None: return out
    mk = mask_at(out.shape[1:3]).permute(0, 2, 3, 1).to(out.dtype)
    return out * mk

def swap_conv(conv):
    new = PartialConv2d(conv.in_channels, conv.out_channels, conv.kernel_size,
                        conv.stride, conv.padding, conv.dilation,
                        conv.groups, bias=conv.bias is not None)
    new.load_state_dict(conv.state_dict())
    return new

def make_partial_convnext(model):
    model.stem[0] = swap_conv(model.stem[0])
    model.stem.register_forward_hook(nchw_hook)
    for stage in model.stages:
        if not isinstance(stage.downsample, nn.Identity):
            stage.downsample[1] = swap_conv(stage.downsample[1])
            stage.downsample.register_forward_hook(nchw_hook)
        for blk in stage.blocks:
            blk.conv_dw = swap_conv(blk.conv_dw)
            blk.mlp.act.register_forward_hook(nhwc_hook)
            blk.register_forward_hook(nchw_hook)
    return model

class PartialConvNeXt(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = make_partial_convnext(model)

    def forward(self, x, mask=None):
        if mask is None:  # 自動偵測：三通道皆為 0 的像素視為無效
            mask = (x.detach().abs().amax(dim=1, keepdim=True) > 0).to(x.dtype)
        MaskState.mask = mask
        f = self.m.forward_features(x)
        mk = mask_at(f.shape[-2:]).to(f.dtype)
        pooled = (f * mk).sum((2, 3), keepdim=True) / mk.sum((2, 3), keepdim=True).clamp(min=1)
        h = self.m.head
        z = h.flatten(h.norm(pooled))
        z = h.pre_logits(z)
        return h.fc(z)

def build_model(model_type, pretrained=True, num_classes=13):
    base = timm.create_model(model_type, pretrained=pretrained, num_classes=num_classes)
    if "convnextv2_tiny.fcmae_ft_in22k_in1k" in model_type:
        return PartialConvNeXt(base)
    if "mobilenetv4_conv_medium.e500_r224_in1k" in model_type:
        return PartialMobileNet(base)
    raise ValueError(model_type)

def make_partial_mobilenet(model):
    # 1. 只換 kernel > 1 的卷積（stem、depthwise）；1x1 不需要
    def replace(module):
        for name, child in module.named_children():
            if type(child) is nn.Conv2d and max(child.kernel_size) > 1:
                setattr(module, name, swap_conv(child))
            else:
                replace(child)
    replace(model)

    # 2. 每個 BN（含 BatchNormAct2d）輸出後清掉黑區
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.register_forward_hook(nchw_hook)
    return model

class PartialMobileNet(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = make_partial_mobilenet(model)

    def forward(self, x, mask=None):
        if mask is None:
            mask = (x.detach().abs().amax(dim=1, keepdim=True) > 0).to(x.dtype)
        MaskState.mask = mask
        f = self.m.forward_features(x)                     # (B,C,h,w)
        mk = mask_at(f.shape[-2:]).to(f.dtype)
        pooled = (f * mk).sum((2, 3), keepdim=True) / mk.sum((2, 3), keepdim=True).clamp(min=1)
        return self.m.forward_head(pooled)                 # 對 1x1 的特徵圖池化不會改變數值

    def train(self, mode=True):
        super().train(mode)
        if mode:                                           # 凍結 BN 統計量，避免被黑區污染
            for mod in self.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.eval()
        return self