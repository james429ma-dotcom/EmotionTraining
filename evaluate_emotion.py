import os
import torch
import torch.nn as nn

from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from sklearn.metrics import confusion_matrix, classification_report


# =========================
# SETTINGS
# =========================

TEST_DIR = "test"

MODEL_PATH = "models/emotion_resnet18_v4.pth"

BATCH_SIZE = 32


# =========================
# DEVICE
# =========================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using:", device)


# =========================
# TRANSFORM
# =========================

test_transform = transforms.Compose([
    transforms.Grayscale(3),
    transforms.Resize((224,224)),
    transforms.PILToTensor(),
    transforms.ConvertImageDtype(torch.float),
    transforms.Normalize(
        [0.485,0.456,0.406],
        [0.229,0.224,0.225]
    )
])

# =========================
# DATA
# =========================

test_data = ImageFolder(
    TEST_DIR,
    transform=test_transform
)


test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)


classes = test_data.classes

print("Classes:")
print(classes)

print("Test images:", len(test_data))


# =========================
# MODEL
# =========================

model = models.efficientnet_b0(
    weights=None
)


model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    7
)


checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)


model.load_state_dict(
    checkpoint["model_state"]
)


model = model.to(device)

model.eval()


print(
    "Loaded model accuracy:",
    checkpoint["accuracy"]
)


# =========================
# EVALUATION
# =========================

all_predictions = []
all_labels = []

correct = 0
total = 0


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)


        outputs = model(images)


        _, predicted = torch.max(
            outputs,
            1
        )


        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()


        all_predictions.extend(
            predicted.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )



accuracy = (
    100 * correct / total
)


print()
print("====================")
print(
    f"Accuracy: {accuracy:.2f}%"
)
print("====================")


# =========================
# CLASS REPORT
# =========================

print("\nClassification Report\n")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=classes
    )
)


# =========================
# CONFUSION MATRIX
# =========================

print("\nConfusion Matrix\n")

matrix = confusion_matrix(
    all_labels,
    all_predictions
)


print(matrix)
