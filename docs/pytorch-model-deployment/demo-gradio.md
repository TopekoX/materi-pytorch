# Demo Gradio

## Learning objectives

- Membuat antarmuka dengan `gr.Interface`.
- Menjalankan demo dan membagikannya.

## Judul dan deskripsi

```python
import gradio as gr

title = "FoodVision Mini 🍕🥩🍣"
description = "An EfficientNetB2 feature extractor computer vision model to classify images of food as pizza, steak or sushi."
article = "Created at [Belajar PyTorch](https://TopekoX.github.io/materi-pytorch/)."
```

| Variabel | Muncul di |
|---|---|
| `title` | Judul di atas antarmuka |
| `description` | Penjelasan singkat di bawah judul |
| `article` | Keterangan tambahan, misalnya di mana model dibuat |

`description` dan `article` mendukung Markdown dan HTML, jadi bisa berisi tautan.

## Interface

```python
demo = gr.Interface(fn=predict,
                    inputs=gr.Image(type="pil"),
                    outputs=[gr.Label(num_top_classes=3, label="Predictions"),
                             gr.Number(label="Prediction time (s)")],
                    examples=example_list,
                    title=title,
                    description=description,
                    article=article)

demo.launch(debug=False,
            share=True)
```

| Bagian | Arti |
|---|---|
| `fn=predict` | Fungsi yang memetakan masukan ke keluaran |
| `gr.Image(type="pil")` | Masukan berupa gambar, diberikan ke fungsi sebagai gambar PIL |
| `gr.Label(num_top_classes=3)` | Menampilkan tiga kelas dengan probabilitas tertinggi |
| `gr.Number(...)` | Menampilkan angka waktu prediksi |
| `debug=False` | Tidak menampilkan error secara rinci di notebook |
| `share=True` | Membuat tautan publik |

`outputs` berupa **list** karena `predict` mengembalikan **dua** nilai; urutannya harus sama. Kalau kelasnya ada 1000, `num_top_classes=3` tetap hanya menampilkan tiga teratas.

## Mencoba demo

Setelah dijalankan, muncul antarmuka di notebook dan sebuah **tautan publik**. Klik salah satu contoh atau unggah fotomu, lalu tekan *Submit*.
Ada juga tombol **Flag** untuk menandai prediksi yang salah, berguna untuk mencari kelemahan model.

!!! warning "Tautan sementara"
    Tautan dari `share=True` **kedaluwarsa setelah 72 jam**. Untuk tautan permanen, kita pakai Hugging Face Spaces.

## Ringkasan

- `gr.Interface` = fungsi + masukan + keluaran + keterangan.
- `launch(share=True)` memberi tautan publik sementara.
