import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split

# ================= CONFIG =================
DATASET_PATH = "."          # folder containing real/ and fake/
BATCH_SIZE = 16
EPOCHS = 10
LR = 1e-4
IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", DEVICE)

# ================= TRANSFORMS =================
train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ================= DATASET =================
full_data = datasets.ImageFolder(DATASET_PATH, transform=train_tf)

train_size = int(0.8 * len(full_data))
val_size = len(full_data) - train_size

train_data, val_data = random_split(full_data, [train_size, val_size])
val_data.dataset.transform = val_tf

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)

# ================= MODEL =================
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# Freeze all layers except layer4 and fc
for name, param in model.named_parameters():
    if "layer4" not in name and "fc" not in name:
        param.requires_grad = False

# Replace classifier
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(DEVICE)

# ================= LOSS & OPTIMIZER =================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LR)

# ================= TRAINING LOOP =================
for epoch in range(EPOCHS):
    model.train()
    correct = 0
    total = 0
    loss_sum = 0.0

    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)

        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)

        loss.backward()
        optimizer.step()

        loss_sum += loss.item()
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)

    train_acc = correct / total
    avg_loss = loss_sum / len(train_loader)

    # ---------- Validation ----------
    model.eval()
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)

            val_correct += (out.argmax(1) == y).sum().item()
            val_total += y.size(0)

    val_acc = val_correct / val_total

    print(f"Epoch {epoch + 1}/{EPOCHS}")
    print(f"Loss: {avg_loss:.4f}")
    print(f"Train Acc: {train_acc:.4f}")
    print(f"Val Acc: {val_acc:.4f}")
    print("-" * 30)

# ================= SAVE MODEL =================
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "deepfake_model.pth"
)

torch.save(model.state_dict(), MODEL_PATH)

print("Training finished.")
print("Model saved at:", MODEL_PATH)
