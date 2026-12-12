# Skrip Food Vision Big

## Learning objectives

- Membuat `model.py`, `app.py`, dan `requirements.txt` untuk FoodVision Big.

## `model.py`

Isinya **sama** dengan versi Mini, karena arsitekturnya sama dan jumlah kelas diatur lewat argumen. Salin selnya, ganti baris pertama menjadi:

```python
%%writefile demos/foodvision_big/model.py
```

## `app.py`

```python
%%writefile demos/foodvision_big/app.py
### 1. Imports and class names setup ###
import gradio as gr
import os
import torch

from model import create_effnetb2_model
from timeit import default_timer as timer
from typing import Tuple, Dict

# Setup class names
with open("class_names.txt", "r") as f: # reading them in from class_names.txt
    class_names = [food_name.strip() for food_name in f.readlines()]

### 2. Model and transforms preparation ###
effnetb2, effnetb2_transforms = create_effnetb2_model(
    num_classes=101, # could also use len(class_names)
)

effnetb2.load_state_dict(
    torch.load(
        f="09_pretrained_effnetb2_feature_extractor_food101_20_percent.pth",
        map_location=torch.device("cpu"), # load to CPU
    )
)

### 3. Predict function ###
def predict(img) -> Tuple[Dict, float]:
    """Transforms and performs a prediction on img and returns prediction and time taken.
    """
    start_time = timer()
    img = effnetb2_transforms(img).unsqueeze(0)

    effnetb2.eval()
    with torch.inference_mode():
        pred_probs = torch.softmax(effnetb2(img), dim=1)

    pred_labels_and_probs = {class_names[i]: float(pred_probs[0][i]) for i in range(len(class_names))}
    pred_time = round(timer() - start_time, 4)

    return pred_labels_and_probs, pred_time

### 4. Gradio app ###
title = "FoodVision Big 🍔👁"
description = "An EfficientNetB2 feature extractor computer vision model to classify images of food into 101 different classes."
article = "Created at [Belajar PyTorch](https://TopekoX.github.io/materi-pytorch/)."

example_list = [["examples/" + example] for example in os.listdir("examples")]

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=[
        gr.Label(num_top_classes=5, label="Predictions"),
        gr.Number(label="Prediction time (s)"),
    ],
    examples=example_list,
    title=title,
    description=description,
    article=article,
)

demo.launch()
```

Yang berubah dari versi Mini:

| Bagian | FoodVision Mini | FoodVision Big |
|---|---|---|
| Nama kelas | ditulis langsung | dibaca dari `class_names.txt` |
| `num_classes` | 3 | 101 |
| File bobot | model 3 kelas | model Food101 |
| Judul dan deskripsi | tiga makanan | 101 makanan |
| `num_top_classes` | 3 | 5 |

Fungsi `predict` tidak berubah sama sekali.

## `requirements.txt`

Juga sama dengan versi Mini:

```python
%%writefile demos/foodvision_big/requirements.txt
torch==1.12.0
torchvision==0.13.0
gradio==3.1.4
```

## Ringkasan

- Hanya `app.py` yang perlu disesuaikan; sisanya dipakai ulang.
