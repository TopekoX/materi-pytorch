# Dataset Eksperimen

## Learning objectives

- Mengunduh dataset 10% dan 20% dengan `download_data`.
- Memahami kenapa sebaiknya memulai dengan subset kecil.

Kita sudah punya data 10%, tetapi untuk kelengkapan kita unduh lagi bersama versi 20%. Prinsipnya: jika memulai dari seluruh Food101 (101.000 gambar), tetap disarankan memisahkan subset acak
di awal supaya eksperimen cepat. Setelah menemukan yang berhasil, baru model dilatih lebih lama dengan data lebih besar.

Dua dataset itu dibuat dari Food101 dengan notebook "custom data creation" di repositori materi: pizza, steak, sushi 10%, dan pizza, steak, sushi 20% (data dua kali lipat).

Saat mengunduh dari GitHub, gunakan tautan **raw**. Memakai fungsi `download_data` yang sudah dibuat:

```python
# 10% data
data_10_percent_path = download_data(
    source="https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip",
    destination="pizza_steak_sushi")

# 20% data
data_20_percent_path = download_data(
    source="https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi_20_percent.zip",
    destination="pizza_steak_sushi_20_percent")
```

Karena data 10% sudah ada, unduhannya dilewati; yang 20% diunduh dan diekstrak. Sekarang ada dua folder data.

!!! note "Bila punya komputasi tak terbatas"
    Jika waktu dan komputasi tak terbatas, pilihlah model dan dataset terbesar yang bisa didapat. Namun tujuan kita adalah model yang baik **dan** cukup kecil untuk perangkat seluler atau peramban.

**Tantangan:** ubah kedua dataset menjadi DataLoader. Ingat, kita memakai **data uji yang sama** untuk semua eksperimen, jadi cukup membuat satu DataLoader uji.

## Ringkasan

- Mulai dengan subset kecil agar eksperimen cepat; skala ke data penuh setelah ada yang berhasil.
- Dua dataset: pizza, steak, sushi 10% dan 20%, diunduh dengan `download_data`.
- Satu data uji untuk semua eksperimen.
