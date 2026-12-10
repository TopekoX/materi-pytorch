# Melatih Model V1

## Learning objectives

- Melatih `model_1` memakai `train_step` dan `test_step`.
- Membandingkan hasil dan waktu training di CPU dan GPU.
- Memahami mengapa GPU tidak selalu lebih cepat.

## Loop optimisasi

Kita gabungkan dua fungsi tadi. Model ini memakai layer non-linear dan berjalan di GPU, jadi kita bandingkan lamanya dengan
model di CPU.

```python
from timeit import default_timer as timer

torch.manual_seed(42)

# Mulai timer
train_time_start_on_gpu = timer()

# Jumlah epoch (sama seperti sebelumnya agar eksperimen sebanding)
epochs = 3

# Loop optimisasi dan evaluasi dengan train_step dan test_step
for epoch in tqdm(range(epochs)):
    print(f"Epoch: {epoch}\n---------")

    train_step(model=model_1,
               data_loader=train_dataloader,
               loss_fn=loss_fn,
               optimizer=optimizer,
               accuracy_fn=accuracy_fn,
               device=device)

    test_step(model=model_1,
              data_loader=test_dataloader,
              loss_fn=loss_fn,
              accuracy_fn=accuracy_fn,
              device=device)

train_time_end_on_gpu = timer()
total_train_time_model_1 = print_train_time(start=train_time_start_on_gpu,
                                            end=train_time_end_on_gpu,
                                            device=device)
```

- Seluruh loop optimisasi hanya beberapa baris, berkat fungsi yang sudah dibuat.
- Optimizer dan loss function sudah dibuat pada sub-bab sebelumnya. Boleh ditaruh di sini juga agar semuanya di satu tempat.
- `train_step` tidak butuh nama parameter yang salah. (Kalau muncul error `unexpected keyword`, periksa nama parameternya:
  misalnya `loss_fn`, bukan `loss`.)
- Karena kita ingin membandingkan dengan `model_0`, jumlah epoch dibuat sama (tiga).

## Hasil

Selama training, progress bar muncul dan hasil dicetak di akhir tiap epoch: loss latih, akurasi latih, loss uji, dan akurasi uji.
Nilainya membaik tiap epoch, tanda yang bagus.

Pada percobaan di sini:

- `model_1` (dengan layer non-linear, di GPU) **tidak mengalahkan** `model_0` (baseline) dari sisi hasil.
- Waktu training di GPU hanya **sedikit** lebih cepat dibanding baseline di CPU.

Angka di lingkunganmu bisa berbeda. Machine learning memakai keacakan, dan GPU yang dipakai bisa berbeda dengan yang dipakai di
sini (pada percobaan ini GPU relatif cepat untuk *inference*). Jika angkamu sepuluh kali lebih tinggi, periksa kodemu; jika sepuluh
kali lebih rendah, berarti hardware-mu cepat.

## Mengapa GPU tidak jauh lebih cepat?

Penyebabnya kemungkinan karena dataset kita tidak terlalu kompleks dan modelnya tidak terlalu besar: hanya beberapa layer dan 60.000
gambar 28 × 28. Makin banyak parameter model dan makin banyak fitur data, makin lama waktunya. Dan bahkan kadang model justru
**lebih cepat di CPU** daripada GPU untuk kode yang sama.

!!! note "Mengapa model bisa lebih cepat di CPU?"
    Bergantung pada data dan perangkat keras, ada dua alasan utama:

    1. **Overhead menyalin data dan model** ke dan dari GPU lebih besar daripada keuntungan komputasi yang ditawarkan GPU.
       Data secara bawaan ada di CPU. Menyalinnya ke memori GPU memerlukan waktu, dan meskipun GPU menghitung lebih cepat begitu data
       ada di sana, tetap ada bolak-balik antara CPU dan GPU.
    2. **CPU yang dipakai lebih mumpuni** dalam kemampuan komputasi daripada GPU-nya. Ini lebih jarang. Biasanya GPU modern lebih
       cepat menjalankan algoritma deep learning, tetapi waktu komputasi sangat bergantung pada perangkat kerasmu.

    Keuntungan kecepatan terbesar dari GPU didapat pada model yang lebih besar, dataset yang lebih besar, dan layer yang
    lebih berat secara komputasi.

Bacaan tambahan yang bagus tentang cara memaksimalkan GPU: artikel *Making Deep Learning Go Brrrr From First Principles* (Horace He,
yang bekerja di PyTorch). Isinya membahas komputasi, *bandwidth* (biaya memindahkan data dari satu tempat ke tempat lain,
seperti menyalin dari CPU ke GPU), dan *overhead* (semua hal lain). Mungkin ada istilah yang belum familier, itu tidak apa-apa.

## Kesimpulan sementara

Saat ini model baseline justru berkinerja terbaik dari sisi hasil. Untuk perangkat keras di percobaan ini, CUDA sedikit lebih cepat,
tetapi baseline masih lebih baik daripada `model_1`. Jadi, kita harus terus bereksperimen.

## Ringkasan

- `train_step` dan `test_step` membuat loop optimisasi hanya beberapa baris.
- `model_1` (non-linear, GPU) tidak mengalahkan baseline pada percobaan ini, dan hanya sedikit lebih cepat.
- GPU tidak selalu lebih cepat karena overhead penyalinan data dan skala data/model yang kecil.
- Baseline tetap yang terbaik sejauh ini. Lanjutkan bereksperimen.
