# Menjalankan Eksperimen

## Learning objectives

- Menjalankan kode eksperimen dan membaca keluarannya.
- Memahami pentingnya eksperimen awal yang cepat.

Saatnya menjalankan seri eksperimen pertama yang dilacak secara terprogram. Tambahkan `%%time` di awal sel agar terlihat berapa lama seluruhnya berjalan.

```python
%%time
# (kode loop eksperimen dari sub-bab sebelumnya)
```

Keluarannya berupa komentar langsung selama training: nomor eksperimen, model, DataLoader, dan jumlah epoch, lalu pesan pembuatan model baru, pembuatan `SummaryWriter` yang menyimpan ke folder
seperti `runs/<tanggal>/data_10_percent/effnetb0/5_epochs`, serta loss dan akurasi tiap epoch. Pola yang muncul:

```text title="Output (bentuk)"
[INFO] Experiment number: 1
[INFO] Model: effnetb0
[INFO] DataLoader: data_10_percent
[INFO] Number of epochs: 5
[INFO] Created new effnetb0 model.
[INFO] Created SummaryWriter, saving to: runs/<tanggal>/data_10_percent/effnetb0/5_epochs...
... (loss dan akurasi tiap epoch) ...
--------------------------------------------------
[INFO] Experiment number: 2
...
```

Angka loss, akurasi, dan waktu bergantung pada lingkungan dan GPU yang dipakai.

Setelah selesai, semua delapan eksperimen telah berjalan. Kini ada folder `models` berisi delapan model terlatih (`.pth`) dan folder `runs` berisi log tiap eksperimen, per tanggal dan per eksperimen.

## Waktu eksekusi

Pada percobaan sumber, kedelapan eksperimen selesai dalam sekitar lima menit di GPU Colab (Tesla P100). Waktu bisa berbeda tergantung hardware dan jumlah data. Intinya:
**eksperimen awal sebaiknya hanya memakan beberapa menit**. Menunggu lebih dari sepuluh menit untuk satu eksperimen di awal sudah terlalu lama; idealnya di bawah tiga menit supaya bisa cepat berpindah
antar model.

Kita bisa saja membaca angka satu per satu dari output untuk mencari model terbaik (akurasi uji tertinggi atau loss uji terendah), tetapi lebih baik melihatnya secara visual. Itulah gunanya TensorBoard.

**Tantangan:** coba lihat semua log dengan TensorBoard dan cari eksperimen dengan hasil terbaik.

## Ringkasan

- Satu sel menjalankan 8 eksperimen, menyimpan 8 model dan 8 folder log.
- Eksperimen awal harus cepat (beberapa menit).
- Alih-alih membaca angka satu per satu, lihat hasilnya dengan TensorBoard.
