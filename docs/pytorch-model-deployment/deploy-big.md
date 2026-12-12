# Deploy Food Vision Big

## Learning objectives

- Mengemas folder FoodVision Big.
- Mengunggah lewat antarmuka web Spaces.

## Zip dan unduh

```python
!cd demos/foodvision_big && zip -r ../foodvision_big.zip * -x "*.pyc" "*.ipynb" "*__pycache__*" "*ipynb_checkpoints*"

try:
    from google.colab import files
    files.download("demos/foodvision_big.zip")
except:
    print("Not running in Google Colab, can't use google.colab.files.download()")
```

Ekstrak zipnya di komputermu.

## Mengunggah lewat web

Kali ini kita coba cara lain agar mengenal keduanya.

1. Buat Space baru, misalnya `foodvision_big` (lisensi MIT, SDK Gradio, Public).
2. Opsional: edit `README.md` untuk mengganti emoji.
3. Di **Files and versions**, pilih **Add file → Upload files**, lalu unggah `app.py`, `model.py`, `class_names.txt`, `requirements.txt`, dan file `.pth`. Tekan **Commit changes**.

File model yang besar otomatis disimpan dengan Git LFS dan butuh beberapa saat untuk terunggah.

Selagi file belum lengkap, Space akan menampilkan **runtime error**. Itu wajar, karena `app.py` mencari file yang belum ada.

## Folder `examples`

Saat materi ini disusun, antarmuka web tidak bisa mengunggah folder. Triknya:

1. **Add file → Create new file**, beri nama `examples/demo_to_delete_later.txt`. Tanda `/` otomatis membuat folder.
2. Unggah gambar contoh ke dalam folder `examples`.
3. Hapus file teks tadi.

## Menjalankan

Kalau semua file sudah ada tetapi masih error, buka **Settings** lalu pilih **Factory reboot** untuk memulai ulang Space.

Setelah status **Running**, coba berbagai foto makanan. Menyeret file satu per satu cocok untuk proyek kecil; untuk proyek besar yang sering berubah, git lebih praktis.

## Keterbatasan yang terlihat

Coba unggah gambar **bukan makanan**, misalnya foto mobil. Model tetap menjawab dengan nama makanan (dalam materi, mobil Cybertruck ditebak sebagai es krim),
karena ia hanya mengenal 101 kelas dan tidak punya jawaban "bukan makanan".

Inilah salah satu alasan men-deploy model: kita jadi menemukan titik lemahnya.

## Ringkasan

- Space bisa diisi lewat web tanpa terminal.
- FoodVision Big online; keterbatasannya pada gambar bukan makanan.
