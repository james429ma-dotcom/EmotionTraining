import os
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets
from torchvision import transforms
from torchvision import models

from torch.utils.data import DataLoader


# =====================================================
# SETTINGS
# =====================================================

TRAIN_DIR = "train"
TEST_DIR = "test"

MODEL_DIR = "models"
MODEL_PATH = os.path.join(
    MODEL_DIR,
    "emotion_resnet18_v3.pth"
)

EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 1e-4

os.makedirs(MODEL_DIR, exist_ok=True)


# =====================================================
# DEVICE
# =====================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using:", device)


# =====================================================
# TRANSFORMS
# =====================================================

train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(5),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

test_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# =====================================================
# DATASETS
# =====================================================

train_data = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

test_data = datasets.ImageFolder(
    TEST_DIR,
    transform=test_transform
)

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

print("Classes:", train_data.classes)
print("Training Images:", len(train_data))
print("Testing Images:", len(test_data))


# =====================================================
# CLASS WEIGHTS
# =====================================================

class_counts = []

for c in train_data.classes:

    folder = os.path.join(TRAIN_DIR, c)

    class_counts.append(
        len(os.listdir(folder))
    )

counts = torch.tensor(
    class_counts,
    dtype=torch.float
)

weights = counts.sum() / (
    len(counts) * counts
)

weights = weights.to(device)

print("Class Counts:", class_counts)
print("Weights:", weights)


# =====================================================
# MODEL
# =====================================================

weights_enum = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights_enum)

# Freeze everything
for param in model.parameters():
    param.requires_grad = False

# Unfreeze last residual block
for param in model.layer4.parameters():
    param.requires_grad = True

# Replace classifier
model.fc = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(
        model.fc.in_features,
        7
    )
)

for param in model.fc.parameters():
    param.requires_grad = True

model = model.to(device)


# =====================================================
# LOSS
# =====================================================

criterion = nn.CrossEntropyLoss(
    weight=weights
)


# =====================================================
# OPTIMIZER
# =====================================================

optimizer = optim.Adam(

    filter(
        lambda p: p.requires_grad,
        model.parameters()
    ),

    lr=LEARNING_RATE,
    weight_decay=1e-4
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(

    optimizer,

    mode='max',

    factor=0.5,

    patience=5
)


# =====================================================
# TRAINING
# =====================================================

best_accuracy = 0.0

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    correct = 0

    total = 0


    for images, labels in train_loader:

        images = images.to(device)

        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(
            outputs,
            1
        )

        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()


    train_accuracy = (
        100.0 * correct / total
    )

    average_loss = (
        running_loss / len(train_loader)
    )


    # ===========================================
    # TEST
    # ===========================================

    model.eval()

    test_correct = 0

    test_total = 0


    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(
                outputs,
                1
            )

            test_total += labels.size(0)

            test_correct += (
                predicted == labels
            ).sum().item()


    test_accuracy = (
        100.0 * test_correct / test_total
    )


    scheduler.step(test_accuracy)

    current_lr = optimizer.param_groups[0]["lr"]


    print(

        f"Epoch {epoch+1:3}/{EPOCHS} | "

        f"Loss {average_loss:.4f} | "

        f"Train {train_accuracy:.2f}% | "

        f"Test {test_accuracy:.2f}% | "

        f"LR {current_lr:.6f}"

    )


    # ===========================================
    # SAVE BEST MODEL
    # ===========================================

    if test_accuracy > best_accuracy:

        best_accuracy = test_accuracy

        torch.save(

            {

                "model_state": model.state_dict(),

                "classes": train_data.classes,

                "accuracy": best_accuracy

            },

            MODEL_PATH

        )

        print(
            f"Saved Best Model ({best_accuracy:.2f}%)"
        )


print()

print("======================================")

print("Training Finished")

print(
    f"Best Accuracy: {best_accuracy:.2f}%"
)

print("======================================")