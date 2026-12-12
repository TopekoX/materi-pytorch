# File requirements.txt

## Learning objectives

- Mendaftar dependensi aplikasi beserta versinya.

## Mengapa diperlukan?

Server Spaces tidak otomatis punya library yang kita pakai. File `requirements.txt` memberi tahu apa saja yang harus dipasang.

```python
%%writefile demos/foodvision_mini/requirements.txt
torch==1.12.0
torchvision==0.13.0
gradio==3.1.4
```

- `torch` untuk menjalankan model.
- `torchvision` untuk model pre-trained dan transform.
- `gradio` untuk antarmuka.

## Mengapa versinya ditulis?

Tanpa nomor versi, server memasang versi terbaru. Kalau versi terbaru berubah cara pakainya, aplikasi bisa error. Menuliskan versi yang sudah terbukti jalan membuatnya stabil.

Untuk melihat versi yang sedang dipakai di notebook:

```python
print(torch.__version__)
print(torchvision.__version__)
print(gr.__version__)
```

!!! note "Sesuaikan versinya"
    Versi di atas adalah versi saat materi ini disusun. Versi setua itu mungkin sudah tidak bisa dipasang di server saat ini.
    Kalau begitu, pakai versi yang muncul dari perintah di atas dan uji aplikasinya kembali.

## Memeriksa isi folder

```python
!ls demos/foodvision_mini
```

Kini isinya lengkap: file `.pth`, `app.py`, `examples`, `model.py`, dan `requirements.txt`.

## Ringkasan

- Satu baris per library, sebaiknya dengan versi.
