"""
ResNet18 猫狗图像分类训练脚本（image-resnet）
----------------------------------------------
数据格式 (catdog.npz):
    train_images  - (N, H, W, 3) uint8，训练集图片（建议打包时缩放至 256×256）
    train_labels  - (N,)         int，0=cat / 1=dog
    val_images    - (M, H, W, 3) uint8，验证集图片
    val_labels    - (M,)         int

    打包示例:
        from PIL import Image
        import numpy as np
        def pack(split_dir, size=256):
            imgs, lbls = [], []
            for cls, lbl in [("cat", 0), ("dog", 1)]:
                for p in Path(split_dir/cls).glob("*.jpg"):
                    imgs.append(np.array(Image.open(p).convert("RGB").resize((size,size))))
                    lbls.append(lbl)
            return np.stack(imgs), np.array(lbls)
        tr_img, tr_lbl = pack(Path("catdog/train"))
        va_img, va_lbl = pack(Path("catdog/val"))
        np.savez('catdog.npz',
                 train_images=tr_img, train_labels=tr_lbl,
                 val_images=va_img,   val_labels=va_lbl)

环境变量:
    DATA_PATH   - catdog.npz 的完整路径，例如 /data/catdog.npz
    OUTPUT_DIR  - 日志输出目录，默认 /data/output
    TASK_TYPE   - image
    MODEL_TYPE  - resnet18
    DATA_NAME   - 数据集名
"""

import os
import sys
import time
import logging
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

# ─────────────────────── 日志配置 ───────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# ─────────────────────── 环境变量 ───────────────────────
DATA_PATH  = os.getenv("DATA_PATH",  "/data/catdog.npz")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "/data/output")
TASK_TYPE  = os.getenv("TASK_TYPE",  "image")
MODEL_TYPE = os.getenv("MODEL_TYPE", "resnet18")
DATA_NAME  = os.getenv("DATA_NAME",  "catdog")

# ─────────────────────── 超参数 ───────────────────────
LR          = float(os.getenv("LR",         "1e-3"))
BATCH_SIZE  = int(os.getenv("BATCH_SIZE",   "32"))
N_EPOCHS    = int(os.getenv("N_EPOCHS",     "10"))
IMG_SIZE    = int(os.getenv("IMG_SIZE",     "224"))
SEED        = int(os.getenv("SEED",         "42"))
FREEZE_BASE = os.getenv("FREEZE_BASE",     "true").lower() == "true"

torch.manual_seed(SEED)
np.random.seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)
DEVICE = torch.device("cpu")  # CPU-only

# ─────────────────────── 图像变换 ───────────────────────
TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std= [0.229, 0.224, 0.225]),
])
VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std= [0.229, 0.224, 0.225]),
])


# ═══════════════════════════════════════════════════════
#  1. 数据读取
# ═══════════════════════════════════════════════════════
def load_npz(path: str):
    """从 .npz 加载图像数据集，返回 (train_images, train_labels, val_images, val_labels)。
    npz 必须包含:
      train_images  (N, H, W, 3) uint8
      train_labels  (N,)         int
      val_images    (M, H, W, 3) uint8
      val_labels    (M,)         int
    """
    data = np.load(path, allow_pickle=False)
    return (data["train_images"], data["train_labels"],
            data["val_images"],   data["val_labels"])


# ═══════════════════════════════════════════════════════
#  2. Dataset
# ═══════════════════════════════════════════════════════
class ImageDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform):
        """
        images: (N, H, W, 3) uint8 numpy array
        labels: (N,)         int   numpy array
        """
        self.images    = images
        self.labels    = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = Image.fromarray(self.images[idx])          # uint8 numpy → PIL
        return self.transform(img), torch.tensor(int(self.labels[idx]), dtype=torch.long)


# ═══════════════════════════════════════════════════════
#  3. 模型
# ═══════════════════════════════════════════════════════
def build_model(n_classes: int, freeze_base: bool):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    if freeze_base:
        for name, param in model.named_parameters():
            if "layer4" not in name and "fc" not in name:
                param.requires_grad = False
    # 替换最后一层
    in_features     = model.fc.in_features
    model.fc        = nn.Linear(in_features, n_classes)
    return model


# ═══════════════════════════════════════════════════════
#  4. 训练 / 评估
# ═══════════════════════════════════════════════════════
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        logits = model(imgs)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += len(labels)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        logits       = model(imgs)
        total_loss  += criterion(logits, labels).item() * len(labels)
        correct     += (logits.argmax(1) == labels).sum().item()
        total       += len(labels)
    return total_loss / total, correct / total


# ═══════════════════════════════════════════════════════
#  5. 主流程
# ═══════════════════════════════════════════════════════
def main():
    log.info("=" * 60)
    log.info("任务类型: %s | 模型类型: %s", TASK_TYPE, MODEL_TYPE)
    log.info("数据文件: %s", DATA_PATH)
    log.info("超参数 — lr=%.4f, bs=%d, epochs=%d, img=%d, freeze=%s",
             LR, BATCH_SIZE, N_EPOCHS, IMG_SIZE, FREEZE_BASE)
    log.info("=" * 60)

    if not os.path.isfile(DATA_PATH):
        log.error("NPZ 文件不存在: %s", DATA_PATH)
        sys.exit(1)

    # 1. 加载数据
    log.info("加载 npz 数据集...")
    train_images, train_labels, val_images, val_labels = load_npz(DATA_PATH)
    log.info("train: %d 张 %s | val: %d 张 %s",
             len(train_labels), train_images.shape[1:],
             len(val_labels),   val_images.shape[1:])

    if len(train_labels) == 0:
        log.error("训练集为空，请检查 NPZ 文件")
        sys.exit(1)

    train_ds = ImageDataset(train_images, train_labels, TRAIN_TRANSFORM)
    val_ds   = ImageDataset(val_images,   val_labels,   VAL_TRANSFORM)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    log.info("训练集: %d | 验证集: %d", len(train_ds), len(val_ds))

    # 2. 模型
    n_classes = 2  # cat / dog
    model     = build_model(n_classes, FREEZE_BASE).to(DEVICE)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p   = sum(p.numel() for p in model.parameters())
    log.info("ResNet18 参数量: %d total, %d trainable (freeze_base=%s)",
             total_p, trainable, FREEZE_BASE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS)

    # 3. 训练循环
    best_val_acc = 0.0
    for epoch in range(1, N_EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        va_loss, va_acc = evaluate(model, val_loader, criterion)
        scheduler.step()
        elapsed = time.time() - t0

        log.info("Epoch %3d/%d | train_loss=%.4f acc=%.4f | val_loss=%.4f acc=%.4f | lr=%.6f | %.1fs",
                 epoch, N_EPOCHS, tr_loss, tr_acc, va_loss, va_acc,
                 optimizer.param_groups[0]["lr"], elapsed)

        if va_acc > best_val_acc:
            best_val_acc = va_acc

    # 4. 输出结果
    log.info("=" * 60)
    log.info("训练完成 — 最佳验证精度: %.4f", best_val_acc)
    log.info("=" * 60)

    log_path = os.path.join(OUTPUT_DIR, "metrics.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"task_type={TASK_TYPE}\n")
        f.write(f"model_type={MODEL_TYPE}\n")
        f.write(f"data_name={DATA_NAME}\n")
        f.write(f"n_train={len(train_ds)}\n")
        f.write(f"n_val={len(val_ds)}\n")
        f.write(f"n_classes={n_classes}\n")
        f.write(f"best_val_accuracy={best_val_acc:.4f}\n")
    log.info("指标已写入: %s", log_path)


if __name__ == "__main__":
    main()
