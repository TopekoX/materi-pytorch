# Skrip app.py

## Learning objectives

- Menyatukan demo menjadi satu skrip.
- Memuat bobot model ke CPU.

## Empat bagian `app.py`

1. **Import dan nama kelas.**
2. **Model dan transform** (termasuk memuat bobot).
3. **Fungsi predict.**
4. **Aplikasi Gradio** beserta perintah `launch`.

## Kode lengkap

```python
%%writefile demos/foodvision_mini/app.py
### 1. Imports and class names setup ###
import gradio as gr
import os
import torch

from model import create_effnetb2_model
from timeit import default_timer as timer
from typing import Tuple, Dict

# Setup class names
class_names = ["pizza", "steak", "sushi"]

### 2. Model and transforms preparation ###
effnetb2, effnetb2_transforms = create_effnetb2_model(
    num_classes=3, # len(class_names) would also work
)

# Load saved weights
effnetb2.load_state_dict(
    torch.load(
        f="09_pretrained_effnetb2_feature_extractor_pizza_steak_sushi_20_percent.pth",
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
title = "FoodVision Mini 🍕🥩🍣"
description = "An EfficientNetB2 feature extractor computer vision model to classify images of food as pizza, steak or sushi."
article = "Created at [Belajar PyTorch](https://TopekoX.github.io/materi-pytorch/)."

# Create examples list from "examples/" directory
example_list = [["examples/" + example] for example in os.listdir("examples")]

demo = gr.Interface(fn=predict,
                    inputs=gr.Image(type="pil"),
                    outputs=[gr.Label(num_top_classes=3, label="Predictions"),
                             gr.Number(label="Prediction time (s)")],
                    examples=example_list,
                    title=title,
                    description=description,
                    article=article)

# Launch the demo!
demo.launch()
```

## Yang perlu diperhatikan

**`from model import ...`** bekerja karena `model.py` berada di folder yang sama dengan `app.py`.

**Path relatif.** Skrip ini akan dijalankan dari dalam folder `foodvision_mini`, jadi path model cukup nama filenya dan contoh cukup `"examples"`. Jangan memakai path Colab.

**`map_location=torch.device("cpu")`.** Model dilatih di GPU. Tanpa argumen ini, PyTorch mencoba memuatnya kembali ke GPU dan error di server yang tidak punya GPU.

**`demo.launch()` tanpa `share=True`.** Di Spaces aplikasinya sudah publik, sehingga `share` tidak diperlukan dan tidak didukung.

!!! tip "Kalau ada import yang terlupa"
    Sering kali kita baru tahu ada `import` yang kurang setelah mencoba menjalankan aplikasi. Itu wajar; baca pesan errornya lalu tambahkan.

## Ringkasan

- `app.py` = import, model, predict, dan antarmuka.
- Muat bobot ke CPU dan panggil `launch()` tanpa `share`.
