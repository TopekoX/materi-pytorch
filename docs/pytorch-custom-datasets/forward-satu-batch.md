# Forward Pass pada Satu Batch

## Learning objectives

- Menguji model dengan satu batch dari DataLoader.
- Memperbaiki error device dan error bentuk pada layer classifier.
- Menyelaraskan bentuk dengan arsitektur CNN Explainer.

Kita lewatkan data ke model untuk memastikan metode `forward` benar dan bentuk input serta outputnya cocok. Ini salah satu cara favorit untuk menguji model.

## Mengambil satu batch

```python
# Ambil satu batch gambar dan label dari DataLoader
image_batch, label_batch = next(iter(train_dataloader_simple))

image_batch.shape, label_batch.shape
```

```text title="Output"
(torch.Size([32, 3, 64, 64]), torch.Size([32]))
```

Mencoba pada satu gambar atau satu batch akan memberi hasil serupa.

## Error pertama: device

```python
model_0(image_batch)
```

Error yang muncul: tipe input `torch.FloatTensor` dan tipe bobot `torch.cuda.FloatTensor` harus sama. Artinya tensor ada di perangkat yang berbeda: batch gambar di CPU,
sedangkan model di GPU. Perbaiki dengan memindahkan data ke device:

```python
model_0(image_batch.to(device))
```

## Error kedua: bentuk

Muncul error baru yang sudah kita duga: `mat1 and mat2 shapes cannot be multiplied`, dengan bentuk seperti `32x2560` dan `10x3`. Di sini `32` adalah ukuran batch dan `10` adalah
jumlah hidden unit. Aturan perkalian matriks mengharuskan dimensi dalam kedua matriks sama. Petunjuknya: lihat layer sebelumnya.

Bentuk keluaran blok konvolusi 2 yang dicetak di `forward` adalah `[32, 10, 16, 16]`. Setelah diratakan oleh `Flatten`, jumlah fiturnya `10 × 16 × 16 = 2560`. Itulah yang harus menjadi
`in_features` layer linear:

```python
nn.Linear(in_features=hidden_units * 16 * 16,
          out_features=output_shape)
```

Jalankan ulang pembuatan model, lalu forward pass. Kini berhasil: keluarannya berukuran `[32, 3]`, yaitu 32 sampel dengan tiga angka (satu per kelas), berada di device `cuda`.
Angkanya acak karena model baru diinisialisasi dan belum dilatih. Bentuk `3` sesuai `output_shape=len(class_names)`.

## Menyelaraskan dengan CNN Explainer

Ukuran ini berbeda dari CNN Explainer: di sana keluaran blok 1 berukuran `30 × 30 × 10`, sedangkan milik kita `32 × 32 × 10`. Rupanya CNN Explainer tidak memakai padding. Jadi
`padding` pada semua layer konvolusi diubah menjadi 0 agar benar-benar mereplikasinya:

```python
nn.Conv2d(in_channels=input_shape, out_channels=hidden_units,
          kernel_size=3, stride=1, padding=0)
```

Menjalankan lagi memunculkan error bentuk, karena bentuknya kini berubah. Keluaran blok 2 menjadi `[32, 10, 13, 13]`, dan `10 × 13 × 13 = 1690`. Maka:

```python
nn.Linear(in_features=hidden_units * 13 * 13,
          out_features=output_shape)
```

Bentuk keluaran blok 1 sekarang `30 × 30 × 10` (dalam urutan PyTorch kanal pertama, `[10, 30, 30]`), sama dengan CNN Explainer, begitu juga blok 2. Kita sudah
mereplikasi modelnya dengan benar.

!!! tip "Biarkan error memberi petunjuk"
    Kamu bisa menghitung bentuk ini dengan tangan lewat rumus bentuk input dan output layer konvolusi, tetapi trik yang lebih nyaman: biarkan pesan error menunjukkan ke mana harus pergi.
    Troubleshooting bentuk seperti ini sangat sering terjadi di deep learning.

Satu forward pass sudah membuktikan data mengalir melalui model. Selanjutnya, kita lihat ringkasan model dengan paket `torchinfo`.

## Ringkasan

- Uji model dengan satu batch: pindahkan data ke device yang sama dengan model.
- `in_features` classifier = `hidden_units × tinggi × lebar` keluaran blok terakhir (`10 × 13 × 13 = 1690` tanpa padding).
- Jika ingin sama dengan CNN Explainer, atur `padding=0`.
- Keluaran model: `[32, 3]`, satu logit per kelas untuk tiap gambar dalam batch.
