# Rangkuman dan Latihan

## Learning objectives

- Mengingat kembali pelajaran utama bab ini.

## Pelajaran utama

1. PyTorch 2.0 **backward compatible**. Kode lama tetap jalan.
2. Fitur utamanya `torch.compile()`, satu baris untuk mempercepat model lewat **operator fusion** dan **graph capture**.
3. Device bisa diatur dengan `with torch.device(...)` atau `torch.set_default_device(...)`.
4. Speedup paling terasa pada GPU berskor **8.0+**, terutama kelas data center.
5. Epoch pertama compiled model **lebih lambat**, jadi compile sekali lalu pakai berulang.
6. Keuntungan baru terlihat pada *training* yang cukup panjang.
7. Makin banyak GPU terpakai, makin besar speedup relatifnya.

## Latihan

1. Jalankan keempat eksperimen di GPU milikmu dan bandingkan dengan hasil di bab ini.
2. Latih 25 atau 50 epoch. Seberapa besar selisih compiled dan tanpa compile?
3. Coba model lain yang lebih besar, atau model berbasis transformer.
4. Coba dataset dan ukuran gambar lain.
5. Terapkan mixed precision training.
6. Coba ganti `torch.no_grad()` dengan `torch.inference_mode()` di `test_step()`.

## Bacaan lanjutan

- Pengumuman peluncuran dan catatan rilis PyTorch 2.0.
- Dokumentasi PyTorch tentang mengubah default device.
- Tulisan Sebastian Raschka tentang mempercepat *training*. Salah satu tipsnya memangkas waktu dari 8,4 menjadi 5,6 menit dengan `torch.compile()`.

## Ringkasan

- Ukur sendiri di perangkatmu. Speedup bergantung pada GPU, data, model, dan lama *training*.
