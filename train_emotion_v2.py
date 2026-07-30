import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# ==========================
# SETTINGS
# ==========================

TRAIN_DIR = "train"
TEST_DIR = "test"

MODEL_DIR = "models"
MODEL_PATH = "models/emotion_model.pth"

EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001

os.makedirs(MODEL_DIR, exist_ok=True)


# ==========================
# DEVICE
# ==========================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================
# DATA AUGMENTATION
# ==========================

train_transform = transforms.Compose([
    transforms.Grayscale(3),
    transforms.Resize((48,48)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5,),
        (0.5,)
    )
])


test_transform = transforms.Compose([
    transforms.Grayscale(3),
    transforms.Resize((48,48)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5,),
        (0.5,)
    )
])


# ==========================
# DATASETS
# ==========================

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
print("Training images:", len(train_data))
print("Testing images:", len(test_data))


# ==========================
# CLASS WEIGHTS
# ==========================

counts = []

for folder in train_data.classes:
    path = os.path.join(
        TRAIN_DIR,
        folder
    )

    counts.append(
        len(os.listdir(path))
    )


weights = 1.0 / torch.tensor(
    counts,
    dtype=torch.float
)

weights = weights / weights.sum()

weights = weights.to(device)


# ==========================
# MODEL
# ==========================

# =========================
# RESNET18 MODEL
# =========================

model = models.resnet18(
    weights="DEFAULT"
)

model.fc = nn.Linear(
    model.fc.in_features,
    7
)

model = model.to(device)


criterion = nn.CrossEntropyLoss(
    weight=weights
)


optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================
# TRAINING
# ==========================

best_accuracy = 0


for epoch in range(EPOCHS):

    model.train()

    running_loss = 0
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
        100 * correct / total
    )


    # ======================
    # TEST
    # ======================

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
        100 * test_correct / test_total
    )


    print(
        f"Epoch {epoch+1}/{EPOCHS} "
        f"Loss:{running_loss:.2f} "
        f"Train:{train_accuracy:.2f}% "
        f"Test:{test_accuracy:.2f}%"
    )


    # save best model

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
            "Saved best model:",
            f"{best_accuracy:.2f}%"
        )


print("Training finished")
print(
    "Best test accuracy:",
    f"{best_accuracy:.2f}%"
)