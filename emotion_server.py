from flask import Flask, Response
import cv2
import torch
import torch.nn as nn
import time

from torchvision import models, transforms


app = Flask(__name__)


# ==========================
# SETTINGS
# ==========================

MODEL_PATH = "models/emotion_resnet18_v4.pth"
FACE_MODEL = "haarcascade_frontalface_default.xml"


# ==========================
# DEVICE
# ==========================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)



# ==========================
# LOAD MODEL
# ==========================

model = models.resnet18(weights=None)


model.fc = nn.Linear(
    model.fc.in_features,
    7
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
print("Classes:", classes)



# ==========================
# TRANSFORM
# ==========================

transform = transforms.Compose([

    transforms.ToPILImage(),

    transforms.Grayscale(
        num_output_channels=3
    ),

    transforms.Resize(
        (224,224)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485,0.456,0.406],
        [0.229,0.224,0.225]
    )

])



# ==========================
# FACE DETECTOR
# ==========================

face_detector = cv2.CascadeClassifier(
    FACE_MODEL
)



# ==========================
# CAMERA
# ==========================

camera = cv2.VideoCapture(
    0,
    cv2.CAP_V4L2
)


camera.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)


camera.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    960
)


camera.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    720
)


camera.set(
    cv2.CAP_PROP_FPS,
    30
)


if not camera.isOpened():

    print("Camera failed")
    exit()


print("Camera started")



# ==========================
# VIDEO STREAM
# ==========================

def generate_frames():

    frame_count = 0

    last_face = None

    last_emotion = "unknown"

    last_confidence = 0


    previous_time = time.time()



    while True:


        success, frame = camera.read()


        if not success:
            break



        frame_count += 1



        # --------------------------
        # FAST FACE DETECTION
        # --------------------------

        scale = 0.5


        small_frame = cv2.resize(
            frame,
            None,
            fx=scale,
            fy=scale
        )


        gray = cv2.cvtColor(
            small_frame,
            cv2.COLOR_BGR2GRAY
        )


        faces = face_detector.detectMultiScale(

            gray,

            scaleFactor=1.1,

            minNeighbors=5,

            minSize=(40,40)

        )



        faces = [

            (
                int(x / scale),
                int(y / scale),
                int(w / scale),
                int(h / scale)
            )

            for (x,y,w,h) in faces

        ]



        if len(faces) > 0:

            last_face = faces[0]

        elif last_face is not None:

            faces = [last_face]



        # --------------------------
        # EMOTION
        # --------------------------

        for (x,y,w,h) in faces:


            if frame_count % 2 == 0:


                pad = 20


                x1 = max(
                    0,
                    x-pad
                )

                y1 = max(
                    0,
                    y-pad
                )

                x2 = min(
                    frame.shape[1],
                    x+w+pad
                )

                y2 = min(
                    frame.shape[0],
                    y+h+pad
                )


                face = frame[
                    y1:y2,
                    x1:x2
                ]


                if face.size != 0:


                    image = transform(face)


                    image = image.unsqueeze(0)


                    image = image.to(device)



                    with torch.no_grad():


                        output = model(image)


                        probabilities = torch.softmax(
                            output,
                            dim=1
                        )


                        confidence, prediction = torch.max(
                            probabilities,
                            1
                        )



                    last_emotion = classes[
                        prediction.item()
                    ]


                    last_confidence = (
                        confidence.item() * 100
                    )



            cv2.rectangle(

                frame,

                (x,y),

                (x+w,y+h),

                (0,255,0),

                3

            )


            cv2.putText(

                frame,

                f"{last_emotion} {last_confidence:.1f}%",

                (x,y-15),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.9,

                (0,255,0),

                2

            )



        # --------------------------
        # FPS
        # --------------------------

        current_time = time.time()


        fps = 1 / max(
            current_time - previous_time,
            0.001
        )


        previous_time = current_time



        cv2.putText(

            frame,

            f"FPS: {fps:.1f}",

            (20,40),

            cv2.FONT_HERSHEY_SIMPLEX,

            1,

            (255,0,0),

            2

        )



        # --------------------------
        # ENCODE
        # --------------------------

        ret, buffer = cv2.imencode(

            ".jpg",

            frame,

            [
                cv2.IMWRITE_JPEG_QUALITY,
                75
            ]

        )


        if not ret:
            continue



        yield (

            b"--frame\r\n"

            b"Content-Type: image/jpeg\r\n\r\n"

            + buffer.tobytes()

            + b"\r\n"

        )




# ==========================
# WEB PAGE
# ==========================

@app.route("/")
def index():

    return """

    <html>

    <head>
    <title>Jetson Emotion AI</title>
    </head>

    <body>

    <h1>
    Live Emotion Detection
    </h1>

    <img src="/video"
    style="width:95%; max-width:960px;">

    </body>

    </html>

    """



@app.route("/video")
def video():

    return Response(

        generate_frames(),

        mimetype=
        "multipart/x-mixed-replace; boundary=frame"

    )



# ==========================
# START
# ==========================

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=5000,

        threaded=True

    )