import cv2
import torch
import torch.nn as nn

from torchvision import models, transforms
from collections import deque, Counter


# ===============================
# SETTINGS
# ===============================

MODEL_PATH = "models/emotion_resnet18_v3.pth"
FACE_MODEL = "haarcascade_frontalface_default.xml"


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ===============================
# LOAD MODEL
# ===============================

model = models.resnet18(
    weights=None
)

model.fc = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(
        model.fc.in_features,
        7
    )
)


checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)


model.load_state_dict(
    checkpoint["model_state"]
)

model.to(device)
model.eval()


classes = checkpoint["classes"]

print("Model loaded")
print(classes)


# ===============================
# PREPROCESSING
# ===============================

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485,0.456,0.406],
        [0.229,0.224,0.225]
    )
])


# ===============================
# FACE DETECTOR
# ===============================

face_detector = cv2.CascadeClassifier(
    FACE_MODEL
)


# ===============================
# CAMERA
# ===============================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera failed")
    exit()


print("Live detection started")
print("Press CTRL+C to stop")


history = deque(maxlen=10)

frame_count = 0


while True:

    ret, frame = camera.read()

    if not ret:
        print("Camera frame failed")
        break


    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )


    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )


    for (x,y,w,h) in faces:

        face = frame[
            y:y+h,
            x:x+w
        ]


        tensor = transform(face)

        tensor = tensor.unsqueeze(0)

        tensor = tensor.to(device)


        with torch.no_grad():

            output = model(tensor)

            probabilities = torch.softmax(
                output,
                dim=1
            )

            confidence, prediction = torch.max(
                probabilities,
                1
            )


        emotion = classes[
            prediction.item()
        ]


        confidence = confidence.item() * 100


        history.append(emotion)


        common = Counter(history).most_common(1)[0][0]


        print(
            f"Emotion: {common} "
            f"Confidence: {confidence:.2f}%"
        )


    # Save every 100 frames
    frame_count += 1

    if frame_count % 100 == 0:

        cv2.imwrite(
            "live_test.jpg",
            frame
        )

        print("Saved live_test.jpg")


camera.release()