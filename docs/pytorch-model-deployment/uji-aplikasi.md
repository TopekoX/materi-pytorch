# Menguji Aplikasi

## Learning objectives

- Memantau proses build dan memperbaiki error.
- Menyematkan aplikasi di notebook.

## Build dan log

Setelah file dikirim, status Space menjadi **Building**. Kalau gagal, buka **Logs** untuk membaca pesan errornya.
Build pertama paling lama; berikutnya lebih cepat karena banyak hal sudah disimpan (*cache*).

## Contoh error: `share=True`

Jika `app.py` masih berisi `demo.launch(share=True)`, muncul pesan bahwa **share tidak didukung di Spaces**.

Cara memperbaiki langsung di web:

1. Buka tab **Files and versions**.
2. Pilih `app.py`, tekan **Edit**.
3. Ubah menjadi `demo.launch()`.
4. Simpan (*commit*). Space akan membangun ulang otomatis.

Perbaiki juga di notebook agar tidak terulang. Karena perubahan dibuat di web, ambil ke komputer dengan:

```bash
git pull
```

Setelah status menjadi **Running**, coba contoh gambar dan unggah fotomu sendiri.

## Menyematkan di notebook

```python
from IPython.display import IFrame

IFrame(src="https://hf.space/embed/NAMA_PENGGUNA/foodvision_mini/+", width=900, height=750)
```

`IFrame` menampilkan halaman web lain di dalam notebook. Dengan cara ini satu notebook bisa berisi penjelasan eksperimen sekaligus model yang bisa dicoba.

!!! note "Alamat embed"
    Format alamat di atas berasal dari saat materi ini disusun. Kalau tidak tampil, ambil alamat terbaru dari menu *Embed this Space* di halaman Space-mu.

## Ringkasan

- Baca log bila build gagal.
- FoodVision Mini kini online dan bisa dibagikan.
