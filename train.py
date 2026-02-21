import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, models
import os
import wandb
from datasets import load_dataset
from huggingface_hub import HfApi
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# ==========================
# Configuration
# ==========================
BATCH_SIZE = 16  # Reduced from 32 to prevent OOM "Killed" error
NUM_CLASSES = 10
EPOCHS = 2
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WANDB_PROJECT = "cifar10-subset-training"
HF_REPO_ID = "YourHuggingFaceUsername/cifar10-resnet18" # <-- UPDATE THIS

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

# ==========================
# 5. WandB Init
# ==========================
wandb.init(project=WANDB_PROJECT, config={
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "learning_rate": LR,
    "architecture": "ResNet18",
    "dataset": "Chiranjeev007/CIFAR-10_Subset"
})

# ==========================
# 1-2. Load Dataset from Hugging Face
# ==========================
print("Loading dataset from Hugging Face...")
dataset = load_dataset("Chiranjeev007/CIFAR-10_Subset")

# Handle splits
if 'validation' in dataset:
    val_ds = dataset['validation']
    train_ds = dataset['train']
else:
    print("No validation split found. Splitting 10% from train for validation...")
    split = dataset['train'].train_test_split(test_size=0.1)
    train_ds = split['train']
    val_ds = split['test']

test_ds = dataset['test']

# Limit to 12 samples as requested
train_ds = train_ds.select(range(min(12, len(train_ds))))
val_ds = val_ds.select(range(min(12, len(val_ds))))
test_ds = test_ds.select(range(min(12, len(test_ds))))

# ==========================
# 3. Custom DataLoader & Transforms
# ==========================
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(128), # Reduced from 224 to save memory
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

eval_transform = transforms.Compose([
    transforms.Resize((128, 128)), # Reduced from 224 to save memory
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# The Hugging Face image column is usually 'img' or 'image' and label column 'label'
# Let's write robust functions that account for 'img'
def train_transforms(examples):
    img_list = examples.get("img", examples.get("image"))
    examples["pixel_values"] = [train_transform(image.convert("RGB")) for image in img_list]
    return examples

def eval_transforms(examples):
    img_list = examples.get("img", examples.get("image"))
    examples["pixel_values"] = [eval_transform(image.convert("RGB")) for image in img_list]
    return examples

train_ds.set_transform(train_transforms)
val_ds.set_transform(eval_transforms)
test_ds.set_transform(eval_transforms)

def collate_fn(batch):
    images = torch.stack([x["pixel_values"] for x in batch])
    labels = torch.tensor([x["label"] for x in batch])
    return images, labels

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# ==========================
# 4. Load ResNet-18
# ==========================
print("Loading ResNet-18 model...")
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# ==========================
# Training Loop
# ==========================
best_val_acc = 0.0
best_model_path = "best_resnet18_cifar10.pth"

print("Starting training...")
for epoch in range(EPOCHS):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_loss = running_loss / len(train_loader)
    train_acc = 100 * correct / total

    # Validation
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_loss /= len(val_loader)
    val_acc = 100 * val_correct / val_total

    print(f"Epoch [{epoch+1}/{EPOCHS}] Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")
    
    # 5. Log metrics to WandB for Train & Validation
    wandb.log({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_acc": train_acc,
        "val_loss": val_loss,
        "val_acc": val_acc
    })

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), best_model_path)
        print("Best model saved!")

# ==========================
# Load Best Model for Testing
# ==========================
print("\nLoading best model for test evaluation...")
model.load_state_dict(torch.load(best_model_path))
model.eval()

# ==========================
# Testing & Evaluation
# ==========================
all_preds = []
all_labels = []

test_correct_samples = []
test_incorrect_samples = []

with torch.no_grad():
    for images, labels in test_loader:
        images_dev, labels_dev = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images_dev)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # Collect samples for visualization
        for i in range(len(preds)):
            pred_class = CLASS_NAMES[preds[i].item()]
            true_class = CLASS_NAMES[labels[i].item()]
            
            # Denormalize image for viewing
            img = images[i].permute(1, 2, 0).numpy()
            img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            img = np.clip(img, 0, 1)
            
            sample_info = (img, pred_class, true_class)
            
            if preds[i] == labels[i]:
                if len(test_correct_samples) < 10:
                    test_correct_samples.append(sample_info)
            else:
                if len(test_incorrect_samples) < 10:
                    test_incorrect_samples.append(sample_info)

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

# 10a.) Test Accuracy
test_acc = 100 * (all_preds == all_labels).sum() / len(all_labels)
print(f"\nFinal Test Accuracy: {test_acc:.2f}%")
wandb.log({"test_acc": test_acc})

# 10b.) Class-wise Accuracy
print("\nClass-wise Accuracy:")
class_acc_dict = {}
for i, cls_name in enumerate(CLASS_NAMES):
    idx = (all_labels == i)
    if idx.sum() > 0:
        acc = 100 * (all_preds[idx] == all_labels[idx]).sum() / idx.sum()
    else:
        acc = 0.0
    print(f"{cls_name}: {acc:.2f}%")
    class_acc_dict[cls_name] = acc

# 8. Show Bar Plot of Class-wise accuracy
plt.figure(figsize=(10, 6))
sns.barplot(x=list(class_acc_dict.keys()), y=list(class_acc_dict.values()))
plt.title("Class-wise Test Accuracy")
plt.ylabel("Accuracy (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("class_accuracy_bar.png")
wandb.log({"class_wise_accuracy_bar": wandb.Image("class_accuracy_bar.png")})

# 7. Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
wandb.log({"confusion_matrix": wandb.Image("confusion_matrix.png")})

# Also log wandb's native confusion matrix
wandb.log({"conf_mat_native" : wandb.plot.confusion_matrix(preds=all_preds, y_true=all_labels, class_names=CLASS_NAMES)})

# 9. Log 20 test samples (10 correct, 10 incorrect)
def prepare_wandb_images(samples, title_prefix):
    wandb_images = []
    for img, pred, true in samples:
        caption = f"Pred: {pred} | True: {true}"
        wandb_images.append(wandb.Image(img, caption=caption))
    return wandb_images

wandb.log({
    "Test Samples/Correct": prepare_wandb_images(test_correct_samples, "Correct"),
    "Test Samples/Incorrect": prepare_wandb_images(test_incorrect_samples, "Incorrect")
})

# ==========================
# 6. Push Best Model to Hugging Face
# ==========================
print("\nPushing the best model to Hugging Face Hub...")
try:
    api = HfApi()
    api.create_repo(repo_id=HF_REPO_ID, repo_type="model", exist_ok=True)
    api.upload_file(
        path_or_fileobj=best_model_path,
        path_in_repo="best_resnet18_cifar10.pth",
        repo_id=HF_REPO_ID,
        repo_type="model"
    )
    print(f"Model successfully pushed to: https://huggingface.co/{HF_REPO_ID}")
except Exception as e:
    print(f"Failed to push model to Hugging Face: {e}")
    print("Make sure you update HF_REPO_ID in the code to your username, and are logged in via 'huggingface-cli login'.")

wandb.finish()

# ==========================
# 11. Print Git Commands
# ==========================
print("\n" + "="*50)
print("Run the following commands to push your output plots and code to GitHub:")
print("git add train.py class_accuracy_bar.png confusion_matrix.png requirements.txt best_resnet18_cifar10.pth")
print("git commit -m 'Add Hugging Face training script, evaluation plots, and best model'")
print("git push origin main")
print("="*50 + "\n")
