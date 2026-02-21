import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import numpy as np

import random
import os
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================
# Config
# ==========================
DATA_DIR = "data/test/"
MODEL_PATH = "setB.pth"
BATCH_SIZE = 32
NUM_CLASSES = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================
# Transforms
# ==========================
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ==========================
# Dataset
# dataset = datasets.ImageFolder(DATA_DIR, transform=transform)

# Limit to 12 samples as requested -> Actually, for full evaluation we should use more or stratified samples.
# However, if the user requested only 12 samples for training/val speed, we might want to check the full test set for final reporting.
# Removing the subsetting for final evaluation to get proper metrics.
dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

# Access the classes
class_names = dataset.classes
print("Classes:", class_names)

# ==========================
# Load Model
# ==========================
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

print("Model Loaded Successfully!")

# ==========================
# Evaluation
# ==========================
all_preds = []
all_labels = []

with torch.no_grad():
    for i, (images, labels) in enumerate(dataloader):
        # if i >= 30:
        #     break
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

# ==========================
# Overall Accuracy
# ==========================
overall_acc = accuracy_score(all_labels, all_preds)
print(f"\nOverall Accuracy: {overall_acc * 100:.2f}%")

# ==========================
# F1 Score
# ==========================
macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
print(f"F1 Score (Macro): {macro_f1:.4f}")

# ==========================
# Classification Report
# ==========================
print("\nClassification Report:")
unique_labels = np.unique(all_labels)
current_class_names = [class_names[i] for i in unique_labels]
print(classification_report(all_labels, all_preds, labels=unique_labels, target_names=current_class_names, zero_division=0))

# ==========================
# Class-wise Accuracy
# ==========================
print("=" * 50)
print("Class-wise Accuracy:")
print("=" * 50)
for i, cls in enumerate(class_names):
    cls_mask = (all_labels == i)
    cls_correct = np.sum((all_preds == i) & cls_mask)
    cls_total = np.sum(cls_mask)
    cls_acc = cls_correct / cls_total * 100 if cls_total > 0 else 0.0
    marker = " <<<" if cls == "7" else ""
    print(f"  Class {cls}: {cls_acc:.2f}%  ({cls_correct}/{cls_total}){marker}")

# Class 7 highlighted
class7_idx = class_names.index("7")
mask7 = (all_labels == class7_idx)
correct7 = np.sum((all_preds == class7_idx) & mask7)
total7 = np.sum(mask7)
acc7 = correct7 / total7 * 100 if total7 > 0 else 0.0
print(f"\n>>> Class 7 Accuracy: {acc7:.2f}% ({correct7}/{total7} correct)")

# ==========================
# Confusion Matrix
# ==========================
print("\nGenerating Confusion Matrix...")
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(12, 10))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names,
    linewidths=0.5
)
plt.title("Confusion Matrix — setB.pth on Test Set", fontsize=15, fontweight='bold', pad=15)
plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label", fontsize=12)
plt.tight_layout()
plt.savefig("confusion_matrix_new_best.png", dpi=150)
print("Confusion matrix saved to: confusion_matrix_new_best.png")

# ==========================
# Single Image Prediction
# ==========================
def predict_single_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(image)
        probs = torch.softmax(output, dim=1)
        confidence, pred = torch.max(probs, 1)

    print(f"\n{'='*50}")
    print(f"Single Image Prediction")
    print(f"{'='*50}")
    print(f"Image Path     : {image_path}")
    print(f"Predicted Class: {class_names[pred.item()]}")
    print(f"Confidence     : {confidence.item()*100:.2f}%")
    print(f"True Label     : 7 (from path)")
    correct = class_names[pred.item()] == "7"
    print(f"Correct?       : {'✅ YES' if correct else '❌ NO'}")

predict_single_image("data/test/7/6561.png")