# Cat / Dog / Other Image Classifier

A convolutional neural network (CNN) that classifies an uploaded image as **Cat**, **Dog**, or **Other**, with a browser-based interface for uploading an image and viewing the prediction — including a bounding box drawn around the detected animal.

## Overview

- **Task:** Image classification (3 classes: Cat, Dog, Other)
- **Input size:** 150x150
- **Output:** Softmax probabilities over the 3 classes (argmax for the final prediction)
- **Interface:** HTML/browser-based — upload an image, get a classification + bounding box
- **Datasets used:** Kaggle Cats-vs-Dogs, extended with Kaggle Animals-10 (extra classes folded into "Other")

## How it works

1. User uploads an image through the web interface.
2. The image is preprocessed (resized to 150x150) and passed through the trained CNN.
3. The model outputs class probabilities; the highest-probability class is shown as the prediction.
4. A green bounding box is drawn around the detected cat/dog in the image (via a YOLO model).

## Project structure

```
.
├── app.py              # Flask app + inference code
├── templates/           # HTML interface (upload page, results page)
├── README.md
└── .gitignore
```

> Note: the trained model weights (`cat_dog_model.h5`, `yolov8n.pt`) and any test images are not included in this repo (see `.gitignore`) — they're too large for GitHub. See the training notebook (not included) to reproduce the model, or download the datasets from Kaggle directly.

## Training

The model was trained on Kaggle using the Cats-vs-Dogs dataset, later extended with additional classes from the Animals-10 dataset (grouped into "Other") to make the classifier 3-way instead of binary. Training/validation loss showed a healthy decreasing trend with no significant overfitting.

## Status / known limitations

- Test accuracy dropped somewhat after adding the extra "Other" classes — this is being investigated.

## Tech stack

- Python, TensorFlow/Keras (CNN), Flask
- YOLOv8 (bounding box detection)
- HTML/JS for the browser interface

## Author

Birce Duasu Hasçelik - Software Engineering Student, ML Internship Project
