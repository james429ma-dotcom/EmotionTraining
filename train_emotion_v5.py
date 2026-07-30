import os
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from torch.cuda.amp import autocast, GradScaler


# =========================
# SETTINGS
# =========================

TRAIN_DIR = "train"
TEST_DIR = "test"

MODEL_PATH = "models/emotion_efficientnet_v5.pth"

EPOCHS = 200
BATCH_SIZE = 32


os.makedirs("models", exist_ok=True)


# =========================
# DEVICE
# =========================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using:", device)


if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True



# =========================
# AUGMENTATION
# =========================

train_transform = transforms.Compose([

    transforms.Grayscale(3),

    transforms.Resize((224,224)),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(15),

    transforms.RandomAffine(
        degrees=0,
        translate=(0.10,0.10),
        scale=(0.90,1.10)
    ),

    transforms.RandomPerspective(
        distortion_scale=0.20,
        p=0.30
    ),

    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15
    ),

    transforms.GaussianBlur(
        kernel_size=3,
        sigma=(0.1,1.5)
    ),

    transforms.ToTensor(),

    transforms.RandomErasing(
        p=0.20,
        scale=(0.02,0.10),
        ratio=(0.3,3.3)
    ),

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


train_data = ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)


test_data = ImageFolder(
    TEST_DIR,
    transform=test_transform
)


train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True,
    persistent_workers=True
)


test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True,
    persistent_workers=True
)


print("Classes:", train_data.classes)
print("Train:", len(train_data))
print("Test:", len(test_data))



# =========================
# CLASS WEIGHTS
# =========================


counts = []

for c in train_data.classes:

    counts.append(
        len(
            os.listdir(
                os.path.join(TRAIN_DIR,c)
            )
        )
    )


weights = 1 / torch.tensor(
    counts,
    dtype=torch.float
)


weights = weights / weights.sum()

weights = weights.to(device)



# =========================
# MODEL
# =========================


model = models.efficientnet_b0(
    weights="DEFAULT"
)


# Freeze backbone first

for param in model.features.parameters():
    param.requires_grad = False



# Replace classifier with dropout

model.classifier = nn.Sequential(

    nn.Dropout(0.4),

    nn.Linear(
        model.classifier[1].in_features,
        7
    )

)


model = model.to(device)



# =========================
# LOSS
# =========================


criterion = nn.CrossEntropyLoss(
    weight=weights,
    label_smoothing=0.1
)



# =========================
# OPTIMIZER
# =========================


optimizer = optim.AdamW(

    [
        {
            "params": model.features.parameters(),
            "lr": 1e-5
        },

        {
            "params": model.classifier.parameters(),
            "lr": 1e-4
        }

    ],

    weight_decay=1e-4
)



scheduler = optim.lr_scheduler.ReduceLROnPlateau(

    optimizer,

    mode="max",

    factor=0.5,

    patience=10

)


scaler = GradScaler()



# =========================
# TRAIN
# =========================


best_accuracy = 0



for epoch in range(EPOCHS):


    # =====================
    # UNFREEZE
    # =====================

    if epoch == 10:

        print("Unfreezing EfficientNet...")


        for param in model.features.parameters():
            param.requires_grad = True


        optimizer = optim.AdamW(

            [
                {
                    "params": model.features.parameters(),
                    "lr": 5e-6
                },

                {
                    "params": model.classifier.parameters(),
                    "lr": 5e-5
                }

            ],

            weight_decay=1e-4

        )


        scheduler = optim.lr_scheduler.ReduceLROnPlateau(

            optimizer,

            mode="max",

            factor=0.5,

            patience=10

        )



    model.train()


    total = 0
    correct = 0
    loss_total = 0



    for images, labels in train_loader:


        images = images.to(device)
        labels = labels.to(device)


        optimizer.zero_grad()



        with autocast():


            outputs = model(images)


            loss = criterion(
                outputs,
                labels
            )



        scaler.scale(loss).backward()



        scaler.unscale_(optimizer)


        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )



        scaler.step(
            optimizer
        )


        scaler.update()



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


    test_total = 0
    test_correct = 0



    with torch.no_grad():

        for images, labels in test_loader:


            images = images.to(device)
            labels = labels.to(device)


            with autocast():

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



    scheduler.step(
        test_accuracy
    )


    lr = optimizer.param_groups[0]["lr"]



    print(
f"""
Epoch {epoch+1}/{EPOCHS}

Loss: {loss_total:.4f}

Train: {train_accuracy:.2f}%

Test: {test_accuracy:.2f}%

LR: {lr}

"""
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
            "Saved new best:",
            best_accuracy
        )




print("====================")

print("Training Finished")

print(
    "Best Accuracy:",
    best_accuracy
)