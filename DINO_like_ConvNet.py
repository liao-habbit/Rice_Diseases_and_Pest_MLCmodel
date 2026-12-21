import copy, math, os
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from datasets import load_dataset

# ============ 設定 ============
CFG = dict(
    epochs=100,
    batch_size=32,            
    base_lr=2.5e-4,             
    min_lr=1e-6,
    warmup_epochs=10, 
    wd_start=0.04, wd_end=0.4, #weight decay 的週期調整
    mom_start=0.996, mom_end=1.0, #動量的週期調整
    teacher_temp_start=0.04, teacher_temp_end=0.07, # 教師溫度
    teacher_temp_warmup_epochs=30, #教師溫度的週期調整
    student_temp=0.1, #學生溫度
    center_momentum=0.9, #中心化
    out_dim=4096, # projection head 輸出的維度
    freeze_last_layer_epochs=1,
    clip_grad=3.0,
    n_local=8, #局部視角的張數
)

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# ============ Augmentation（照 DINO 的設計） ============
def color_jitter():
    return T.RandomApply([T.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8)

def blur(p, k):
    return T.RandomApply([T.GaussianBlur(k, sigma=(0.1, 2.0))], p=p)

normalize = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

global_t1 = T.Compose([
    T.RandomResizedCrop(224, scale=(0.4, 1.0), interpolation=T.InterpolationMode.BICUBIC),
    T.RandomHorizontalFlip(0.5),
    color_jitter(), T.RandomGrayscale(0.2),
    blur(1.0, 23),
    normalize,
])
global_t2 = T.Compose([
    T.RandomResizedCrop(224, scale=(0.4, 1.0), interpolation=T.InterpolationMode.BICUBIC),
    T.RandomHorizontalFlip(0.5),
    color_jitter(), T.RandomGrayscale(0.2),
    blur(0.1, 23),
    T.RandomSolarize(threshold=128, p=0.2),   # 第二個 global view 加 solarization
    normalize,
])
local_t = T.Compose([
    T.RandomResizedCrop(96, scale=(0.05, 0.4), interpolation=T.InterpolationMode.BICUBIC),
    T.RandomHorizontalFlip(0.5),
    color_jitter(), T.RandomGrayscale(0.2),
    blur(0.5, 9),                              # 96x96 用較小的 kernel
    normalize,
])

# ============ Dataset ============
class MultiCropDataset(Dataset):
    def __init__(self, n_local=8):
        self.ds = load_dataset("ILSVRC/imagenet-1k", split="train")
        self.n_local = n_local
    def __len__(self):
        return len(self.ds)
    def __getitem__(self, i):
        img = self.ds[i]["image"].convert("RGB")
        g = torch.stack([global_t1(img), global_t2(img)])                    # [2,3,224,224]
        l = torch.stack([local_t(img) for _ in range(self.n_local)])         # [8,3,96,96]
        return g, l

train_loader = DataLoader(
    MultiCropDataset(CFG["n_local"]),
    batch_size=CFG["batch_size"], shuffle=True
)

# ============ Model ============
class DINOModel(nn.Module):
    def __init__(self, model_name, out_dim=4096):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False,
                                          num_classes=0, global_pool="avg")
        in_dim = self.backbone.num_features
        # 標準 DINO head：最後 bottleneck 後不加 GELU
        self.projection_head = nn.Sequential(
            nn.Linear(in_dim, 2048), nn.GELU(),
            nn.Linear(2048, 2048), nn.GELU(),
            nn.Linear(2048, 256),
        )
        self.last_layer = nn.utils.parametrizations.weight_norm(
            nn.Linear(256, out_dim, bias=False))
        self.last_layer.parametrizations.weight.original0.data.fill_(1)
        self.last_layer.parametrizations.weight.original0.requires_grad = False  # norm_last_layer
    def forward(self, x):
        feat = self.backbone(x)
        z = F.normalize(self.projection_head(feat), dim=-1)
        return self.last_layer(z)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_name = "convnextv2_tiny.fcmae_ft_in22k_in1k"
student = DINOModel(model_name, CFG["out_dim"]).to(device)
teacher = copy.deepcopy(student).to(device)
for p in teacher.parameters():
    p.requires_grad = False

# ============ Loss（含 centering 與熵監控） ============
class DINOLoss(nn.Module):
    def __init__(self, out_dim, n_crops, student_temp=0.1, center_momentum=0.9):
        super().__init__()
        self.n_crops = n_crops
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))
        self.stats = {}
    def forward(self, student_output, teacher_output, teacher_temp):
        # student_output: [n_crops*B, K]；teacher_output: [2*B, K]
        student_output = student_output.float()
        teacher_output = teacher_output.float()
        s_chunks = (student_output / self.student_temp).chunk(self.n_crops)
        t_prob = F.softmax((teacher_output - self.center) / teacher_temp, dim=-1)
        t_chunks = t_prob.chunk(2)
        total, n = 0.0, 0
        for iq, q in enumerate(t_chunks):
            for v in range(self.n_crops):
                if v == iq:
                    continue
                total = total + torch.sum(-q * F.log_softmax(s_chunks[v], dim=-1), dim=-1).mean()
                n += 1
        total = total / n
        with torch.no_grad():
            # 監控：單樣本熵（應低）與 batch 平均分布熵（應高）
            ent_sample = -(t_prob * (t_prob + 1e-12).log()).sum(-1).mean()
            mean_p = t_prob.mean(0)
            ent_mean = -(mean_p * (mean_p + 1e-12).log()).sum()
            self.stats = dict(ent_sample=ent_sample.item(), ent_mean=ent_mean.item())
            self.update_center(teacher_output)
        return total
    @torch.no_grad()
    def update_center(self, teacher_output):
        batch_center = teacher_output.mean(dim=0, keepdim=True)
        self.center.mul_(self.center_momentum).add_(batch_center, alpha=1 - self.center_momentum)

criterion = DINOLoss(CFG["out_dim"], 2 + CFG["n_local"],
                     CFG["student_temp"], CFG["center_momentum"]).to(device)

# ============ Schedules（以 step 為單位） ============
def cosine_schedule(base, final, epochs, steps_per_epoch, warmup_epochs=0, start_warmup=0.0):
    warm = np.linspace(start_warmup, base, warmup_epochs * steps_per_epoch) if warmup_epochs > 0 else np.array([])
    iters = np.arange(epochs * steps_per_epoch - len(warm))
    cos = final + 0.5 * (base - final) * (1 + np.cos(np.pi * iters / len(iters)))
    return np.concatenate([warm, cos])

steps_per_epoch = len(train_loader)
E = CFG["epochs"]
lr_peak = CFG["base_lr"] * CFG["batch_size"] / 256
lr_sched  = cosine_schedule(lr_peak, CFG["min_lr"], E, steps_per_epoch, CFG["warmup_epochs"])
wd_sched  = cosine_schedule(CFG["wd_start"], CFG["wd_end"], E, steps_per_epoch)
mom_sched = cosine_schedule(CFG["mom_start"], CFG["mom_end"], E, steps_per_epoch)
tt_sched  = np.concatenate([
    np.linspace(CFG["teacher_temp_start"], CFG["teacher_temp_end"],
                CFG["teacher_temp_warmup_epochs"] * steps_per_epoch),
    np.ones((E - CFG["teacher_temp_warmup_epochs"]) * steps_per_epoch) * CFG["teacher_temp_end"],
])

# ============ Optimizer（bias / norm 不做 weight decay） ============
reg, no_reg = [], []
for n_, p in student.named_parameters():
    if not p.requires_grad:
        continue
    (no_reg if (p.ndim == 1 or n_.endswith(".bias")) else reg).append(p)

    
optimizer = torch.optim.AdamW([
    {"params": reg},
    {"params": no_reg, "weight_decay": 0.0},
])

@torch.no_grad()
def update_teacher(student, teacher, m):
    for ps, pt in zip(student.parameters(), teacher.parameters()):
        pt.data.mul_(m).add_(ps.data, alpha=1 - m)

# ============ Training ============
use_amp = device.type == "cuda"
amp_dtype = torch.bfloat16

def train_one_epoch(epoch):
    student.train()
    teacher.eval()                       # ConvNeXt 用 LayerNorm，eval 無影響
    running = 0.0
    for step, (g, l) in enumerate(train_loader):
        it = epoch * steps_per_epoch + step
        for i, pg in enumerate(optimizer.param_groups):
            pg["lr"] = lr_sched[it]
            if i == 0:
                pg["weight_decay"] = wd_sched[it]
        B = g.size(0)
        # [B,2,3,H,W] -> [2B,3,H,W]（crop-major，和 loss 的 chunk 順序一致）
        g = g.transpose(0, 1).reshape(-1, *g.shape[2:]).to(device, non_blocking=True)
        l = l.transpose(0, 1).reshape(-1, *l.shape[2:]).to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            with torch.no_grad():
                t_out = teacher(g)
            s_out = torch.cat([student(g), student(l)], dim=0)   # 先 2 個 global，再 8 個 local
        loss = criterion(s_out, t_out, tt_sched[it])
        if not torch.isfinite(loss):
            raise RuntimeError("Loss 變成 NaN/Inf，請降低 lr")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), CFG["clip_grad"])
        if epoch < CFG["freeze_last_layer_epochs"]:
            for p in student.last_layer.parameters():
                p.grad = None
        optimizer.step()
        update_teacher(student, teacher, mom_sched[it])
        running += loss.item()
        if (step + 1) % 50 == 0:
            s = criterion.stats
            print(f"Epoch [{epoch+1}/{E}] Step [{step+1}/{steps_per_epoch}] "
                  f"Loss {loss.item():.4f} | lr {lr_sched[it]:.2e} | tT {tt_sched[it]:.3f} "
                  f"| H(sample) {s['ent_sample']:.3f} | H(mean) {s['ent_mean']:.3f} "
                  f"(log K = {math.log(CFG['out_dim']):.3f})")
    return running / steps_per_epoch

for epoch in range(E):
    avg = train_one_epoch(epoch)
    print(f"Epoch [{epoch+1}/{E}] Avg Loss: {avg:.4f}")
    torch.save({
        "student": student.state_dict(), "teacher": teacher.state_dict(),
        "optimizer": optimizer.state_dict(), "center": criterion.center,
        "epoch": epoch + 1,
    }, "convnextv2_dino_checkpoint.pth")

# 另外存 backbone，給 linear probing 用
torch.save(teacher.backbone.state_dict(), "convnextv2_dino_backbone.pth")