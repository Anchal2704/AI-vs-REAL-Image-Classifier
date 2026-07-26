from flask import Flask, request, jsonify
from flask_cors import CORS

import torch
import torch.nn as nn

from torchvision import models, transforms

from PIL import Image

# =========================
# FLASK
# =========================

app = Flask(__name__)

CORS(app)

# =========================
# DEVICE
# =========================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# =========================
# LOAD RESNET MODEL
# =========================

resnet_model = models.resnet18(pretrained=False)

num_features = resnet_model.fc.in_features

resnet_model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(num_features, 2)
)

resnet_model.load_state_dict(
    torch.load(
        "models/acc97.pth",
        map_location=device
    )
)

resnet_model = resnet_model.to(device)

resnet_model.eval()

# =========================
# LOAD NEW EFFICIENTNET MODEL
# =========================

weights = models.EfficientNet_B0_Weights.DEFAULT

efficientnet_model = models.efficientnet_b0(
    weights=weights
)

in_features = efficientnet_model.classifier[1].in_features

efficientnet_model.classifier[1] = nn.Linear(
    in_features,
    2
)

efficientnet_model.load_state_dict(
    torch.load(
        "models/efficientnet.pth",
        map_location=device
    )
)

efficientnet_model = efficientnet_model.to(device)

efficientnet_model.eval()

# =========================
# RESNET TRANSFORM
# =========================

resnet_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================
# EFFICIENTNET TRANSFORM
# =========================

efficientnet_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================
# CLASS NAMES
# =========================

class_names = ['fake', 'real']

# =========================
# PREDICT ROUTE
# =========================

@app.route('/predict', methods=['POST'])

def predict():

    if 'image' not in request.files:

        return jsonify({
            "error": "No image uploaded"
        })

    file = request.files['image']

    model_type = request.form.get('model')

    image = Image.open(file).convert("RGB")

    # =========================
    # SELECT MODEL + TRANSFORM
    # =========================

    if model_type == "Resnet":

        model = resnet_model

        image = resnet_transform(image)

    elif model_type == "EfficientNet":

        model = efficientnet_model

        image = efficientnet_transform(image)

    else:

        return jsonify({
            "error": "Invalid model selected"
        })

    image = image.unsqueeze(0).to(device)

    # =========================
    # PREDICTION
    # =========================

    with torch.no_grad():

        outputs = model(image)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        fake_conf = (
            probabilities[0][0].item() * 100
        )

        real_conf = (
            probabilities[0][1].item() * 100
        )

        _, predicted = torch.max(
            outputs,
            1
        )

    prediction = class_names[
        predicted.item()
    ]

    return jsonify({

        "prediction": prediction,

        "fake_confidence": fake_conf,

        "real_confidence": real_conf
    })

# =========================
# RUN APP
# =========================

if __name__ == '__main__':

    app.run(debug=True)