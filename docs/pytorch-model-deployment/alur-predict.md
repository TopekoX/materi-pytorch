# Rancangan Fungsi Predict

## Learning objectives

- Menentukan masukan dan keluaran demo.
- Memastikan model berada di CPU.

## Masukan, model, keluaran

Untuk FoodVision Mini:

- **Masukan:** gambar makanan.
- **Fungsi:** model EffNetB2.
- **Keluaran:** probabilitas tiap kelas **dan** waktu prediksi.

Waktu prediksi ditampilkan karena kita ingin terus mengawasi kecepatan model di dunia nyata.

Kelas utama Gradio adalah `gr.Interface`, dengan tiga parameter pokok: `fn` (fungsi Python), `inputs`, dan `outputs`. Jadi tugas kita adalah membuat fungsinya.

## Model di CPU

Server gratis Hugging Face Spaces berjalan di CPU (GPU bisa dipakai, tetapi berbayar). Jadi kita pindahkan model ke CPU secara eksplisit:

```python
effnetb2.to("cpu")
next(iter(effnetb2.parameters())).device
```

```text title="Output"
device(type='cpu')
```

`next(iter(...))` mengambil parameter pertama, lalu kita lihat ada di device mana.

## Rancangan

Fungsi `predict` akan:

1. Memulai timer.
2. Mentransformasi gambar untuk EffNetB2.
3. Menaruh model dalam mode evaluasi dan membuat prediksi.
4. Membuat dictionary `{nama kelas: probabilitas}`.
5. Menghitung waktu prediksi.
6. Mengembalikan dictionary dan waktunya.

Bentuk dictionary yang diminta komponen label Gradio seperti ini (angkanya hanya contoh):

```python
{"steak": 0.61, "sushi": 0.30, "pizza": 0.09}
```

## Ringkasan

- Dua keluaran: probabilitas kelas dan waktu.
- Model dipindahkan ke CPU karena server demo gratis memakai CPU.
