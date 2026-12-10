# Mengukur Waktu

## Learning objectives

- Memahami bahwa performa dan kecepatan sering saling bertukar (*trade-off*).
- Membuat fungsi untuk mengukur waktu training.
- Memakai `timeit.default_timer`.

Machine learning sangat eksperimental. Dua hal yang biasanya ingin kita lacak:

1. **Performa** model, misalnya nilai loss dan akurasi.
2. **Seberapa cepat** model berjalan.

Idealnya kita ingin performa tinggi dan model cepat. Tetapi menaikkan performa sering berarti jaringan lebih besar (lebih
banyak layer atau hidden unit) yang bisa memperlambat model karena perhitungannya lebih banyak. Jadi ada *trade-off*. Kecepatan
sangat penting jika model dijalankan di internet, di GPU khusus, atau di perangkat seluler.

Model kita tadi sengaja ditaruh di CPU. Nanti kita bandingkan kecepatannya di CPU dan GPU.

## Fungsi pengukur waktu

Python punya modul `timeit`. `default_timer` memberi waktu persis saat kode mulai, lalu kita ambil waktu saat kode berhenti dan
membandingkan keduanya.

```python
from timeit import default_timer as timer

def print_train_time(start: float, end: float, device: torch.device = None):
    """Mencetak selisih antara waktu mulai dan waktu selesai."""
    total_time = end - start
    print(f"Train time on {device}: {total_time:.3f} seconds")
    return total_time
```

- `start` dan `end` bertipe `float`.
- `device` bawaannya `None`, supaya kita bisa membandingkan kecepatan di perangkat yang berbeda.
- Hasil dicetak dengan tiga angka desimal dan dikembalikan.

## Mencobanya

```python
start_time = timer()
# ... kode (misalnya training model) ...
end_time = timer()
print_train_time(start=start_time, end=end_time, device="cpu")
```

Jika tidak ada kode di antaranya, hasilnya angka yang sangat kecil karena nyaris tidak ada waktu yang berlalu. Jika
di antara dua baris itu ada kode training model, fungsi ini mencetak berapa lama model berlatih. Nilainya bergantung pada
perangkat kerasmu.

Kini semua bagian sudah lengkap: loss function, optimizer, metrik evaluasi, fungsi pengukur waktu, model, dan data. Sub-bab
berikutnya melatih model baseline pertama.

## Ringkasan

- Lacak performa (loss, akurasi) dan kecepatan. Keduanya sering saling bertukar.
- `timeit.default_timer` mencatat waktu mulai dan selesai.
- `print_train_time` mencetak dan mengembalikan lama training.
