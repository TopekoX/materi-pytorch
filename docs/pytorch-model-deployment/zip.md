# Mengunduh File Aplikasi

## Learning objectives

- Mengompres folder demo menjadi zip.
- Mengunduhnya dari Colab.

## Membuat zip

```python
!cd demos/foodvision_mini && zip -r ../foodvision_mini.zip * -x "*.pyc" "*.ipynb" "*__pycache__*" "*ipynb_checkpoints*"
```

| Bagian | Arti |
|---|---|
| `cd demos/foodvision_mini` | Masuk ke folder, agar isi zip tidak dibungkus folder tambahan |
| `zip -r` | Kompres secara rekursif, termasuk isi subfolder |
| `../foodvision_mini.zip` | File hasil, ditaruh satu tingkat di atas |
| `*` | Semua file di folder ini |
| `-x ...` | Kecualikan file yang tidak perlu (cache Python, notebook, checkpoint) |

## Mengunduh

```python
try:
    from google.colab import files
    files.download("demos/foodvision_mini.zip")
except:
    print("Not running in Google Colab, can't use google.colab.files.download(), please manually download.")
```

`google.colab.files` hanya ada di Colab. Browser mungkin meminta izin untuk mengunduh. Kalau bekerja di komputer sendiri, filenya sudah ada di folder `demos`.

## Menguji di komputer sendiri

Sebelum diunggah, aplikasi juga bisa dicoba dulu di komputer lokal. Langkahnya berbeda antar sistem operasi, jadi ikuti dokumentasi Gradio untuk sistemmu.

## Ringkasan

- Seluruh aplikasi dikemas dalam `foodvision_mini.zip`.
