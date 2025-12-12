import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from torchvision import transforms

# === 导入你给的函数 ===
from torchvision.datasets import ImageFolder
from PIL import Image
import json
from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder

# 载入 BLIP2 模型
from lavis.models import load_model_and_preprocess


# ======================
# 数据集定义
# ======================
class COCOFlickrDataset(Dataset):
    def __init__(
        self,
        image_dir_path,
        annotations_path,
        transform=None,
        is_flickr=False,
        prefix=None,
    ):
        self.image_dir_path = image_dir_path
        self.annotations = json.load(open(annotations_path))["annotations"]
        self.is_flickr = is_flickr
        self.transform = transform
        self.prefix = prefix

    def __len__(self):
        return len(self.annotations)

    def get_img_path(self, idx):
        if self.is_flickr:
            return f"{self.image_dir_path}/{self.annotations[idx]['image_id']}.jpg"
        else:
            return f"{self.image_dir_path}/{self.prefix}{self.annotations[idx]['image_id']:012d}.jpg"

    def __getitem__(self, idx):
        image = Image.open(self.get_img_path(idx)).convert("RGB")
        caption = self.annotations[idx]["caption"]
        return self.transform(image), caption


class ImageNetDataset(ImageFolder):
    """Class to represent the ImageNet1k dataset."""

    def __init__(self, root, **kwargs):
        super().__init__(root=root, **kwargs)

    def __getitem__(self, idx):
        sample, target = super().__getitem__(idx)
        return sample, target


# ======================
# 训练脚本
# ======================
def train():
    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # === 加载预训练模型 ===
    model_orig, image_processor, _ = load_model_and_preprocess(
        name="blip2_vicuna_instruct_v2",
        model_type="vicuna7b",
        is_eval=False,
        device=device,
    )

    # 取出视觉 backbone，用于分类
    vision_encoder = model_orig.visual_encoder

    # 冻结 backbone（如果只微调分类头，可以取消注释）
    for param in vision_encoder.parameters():
        param.requires_grad = False

    # 新增分类头
    num_classes = 1000  # ImageNet1k
    classifier = nn.Linear(vision_encoder.num_features, num_classes)

    model = nn.Sequential(
        vision_encoder,
        nn.Flatten(),
        classifier
    ).to(device)

    # === 数据加载 ===
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=image_processor["eval"].transform.normalize.mean,
                             std=image_processor["eval"].transform.normalize.std),
    ])

    dataset = ImageNetDataset(
        root="/desay200T/ct/train_bundles/3rd_party/lyc_mllm/dataset/imagenet",
        transform=transform
    )

    dataloader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=8)

    # === 损失函数 & 优化器 ===
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)

    # === 训练循环 ===
    num_epochs = 10
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            # 前向
            outputs = model(images)
            loss = criterion(outputs, labels)

            # 反向
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / len(dataset)
        acc = 100. * correct / total
        print(f"Epoch [{epoch+1}/{num_epochs}]  Loss: {epoch_loss:.4f}  Acc: {acc:.2f}%")

    # 保存模型
    torch.save(model.state_dict(), "blip2_vicuna_imagenet.pth")


if __name__ == "__main__":
    train()
