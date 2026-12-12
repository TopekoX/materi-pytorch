# Mengenal Gradio

## Learning objectives

- Memahami apa itu Gradio.
- Memasang Gradio di Colab.

## Apa itu Gradio?

**Gradio** adalah cara cepat membuat **demo** model machine learning dengan antarmuka web yang ramah, sehingga siapa pun bisa mencobanya.
Banyak peneliti dan perusahaan memakainya untuk mendemokan hasil riset mereka, misalnya model BLIP (Salesforce) dan Stable Diffusion.

Mengapa membuat demo? Agar orang lain bisa mencoba model kita dan kita bisa menguji model di dunia nyata. Angka di notebook itu bagus, tetapi ujian sebenarnya ada di tangan pengguna.

## Konsep dasar

Gradio memetakan **masukan**, melalui sebuah **fungsi**, menjadi **keluaran**:

![Alur Gradio: gambar masukan, fungsi predict, lalu label dan waktu prediksi](../assets/images/deploy-gradio.svg)

Masukan dan keluarannya sangat fleksibel: gambar, teks, video, audio, data tabel, angka, dan lainnya. Daftar lengkap komponennya ada di dokumentasi Gradio.

## Memasang Gradio

```python
try:
    import gradio as gr
except:
    !pip -q install gradio
    import gradio as gr

print(f"Gradio version: {gr.__version__}")
```

Gradio tidak terpasang bawaan di Colab, jadi blok `except` memasangnya. Instalasinya butuh sekitar satu menit.

!!! note "Versi Gradio"
    Materi ini memakai Gradio 3.1.x. Versi yang lebih baru bisa berbeda cara penulisannya. Kalau ada yang error, periksa dokumentasi versi yang terpasang.

## Ringkasan

- Gradio = masukan → fungsi → keluaran, dalam bentuk halaman web.
- Kita akan memakainya untuk FoodVision Mini.
