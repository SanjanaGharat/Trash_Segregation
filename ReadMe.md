# AI Powered Smart Waste detection/segregation model

This is a deep learning CNN-Fine tuning based Object classification project.
It aims to identify waste type, and process an output command to a further actuator (out of scope) to take appropriate actions.

As a proof-of-concept, the Model is trained on TrashNet10 dataset, consisting of around 2700 images of 6 types of "trash".

The model is an Functional Ensemble model finetuned off VGG19 and MobileNetV3Large (trainable is False).

Training Environment expected:

Python 310-3.12
NVIDIA GPU Acceleration via CUDA: Enabled
Accelerator Fallback type to default CPU
Trained on Ubuntu 24.04 through WSL2. For training on Google Colab, set runtime type to use GPU. For Windows, tensorflow will automatically choose CPU. No modifications required.

Modules required: Listed in Requirements.txt