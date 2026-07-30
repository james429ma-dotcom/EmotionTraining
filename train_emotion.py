import os
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader


# =========================
# SETTINGS
# =========================

TRAIN_DIR = "train"
TEST_DIR = "test"

MODEL_PATH = "models/emotion_resnet18.pth"

EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.0001


# =========================
# DEVICE
# =========================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# =========================
# TRANSFORMS
# =========================

train_transform = transforms.Compose([
    transforms.Grayscale(3),
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485,0.456,0.406],
        [0.229,0.224,0.225]
    )
])


test_transform = transforms.Compose([
    transforms.Grayscale(3),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485,0.456,0.406],
        [0.229,0.224,0.225]
    )
])


# =========================
# DATA
# =========================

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


# =========================
# RESNET18
# =========================

model = models.resnet18(
    weights="DEFAULT"
)


# Change output layer
model.fc = nn.Linear(
    model.fc.in_features,
    7
)


model = model.to(device)


# =========================
# TRAINING
# =========================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


best_accuracy = 0


for epoch in range(EPOCHS):

    model.train()

    correct = 0
    total = 0
    loss_total = 0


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


        loss_total += loss.item()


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


    # =====================
    # TEST
    # =====================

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
        f"Loss:{loss_total:.2f} "
        f"Train:{train_accuracy:.2f}% "
        f"Test:{test_accuracy:.2f}%"
    )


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


print("Training complete")
print(
    "Best test accuracy:",
    f"{best_accuracy:.2f}%"
)