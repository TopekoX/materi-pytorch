# Prediksi Acak

## Learning objectives

- Menulis fungsi `make_predictions` untuk memprediksi sampel data.
- Mengambil sampel acak dari data uji.
- Mengubah probabilitas prediksi menjadi label.

Salah satu langkah favorit setelah melatih model: **membuat dan mengevaluasi prediksi acak dengan model terbaik**. Ikuti motto data explorer:
*visualize, visualize, visualize*. Selain itu, waktu training bergantung pada perangkat keras. Jika kamu menjalankan ulang seluruh sel (*Run all*),
angka waktunya bisa berbeda dari sebelumnya.

## Fungsi `make_predictions`

```python
def make_predictions(model: torch.nn.Module,
                     data: list,
                     device: torch.device = device):
    pred_probs = []
    model.to(device)
    model.eval()
    with torch.inference_mode():
        for sample in data:
            # Siapkan sampel: tambah dimensi batch dan pindahkan ke device
            sample = torch.unsqueeze(sample, dim=0).to(device)

            # Forward pass (keluaran berupa logit)
            pred_logit = model(sample)

            # Logit -> probabilitas prediksi (softmax untuk multiclass)
            pred_prob = torch.softmax(pred_logit.squeeze(), dim=0)

            # Pindahkan ke CPU karena matplotlib tidak bekerja dengan GPU
            pred_probs.append(pred_prob.cpu())

    # Gabungkan list menjadi satu tensor
    return torch.stack(pred_probs)
```

- Model diletakkan di mode evaluasi dan prediksi dilakukan dalam `inference_mode()`.
- Sampel berupa satu gambar `[1, 28, 28]`, jadi kita tambahkan dimensi batch dan pindahkan ke device yang sama dengan model.
- Keluaran model adalah **logit**. Untuk masalah multiclass, logit diubah menjadi probabilitas dengan **softmax**.
- Hasilnya dipindahkan ke CPU (matplotlib tidak bisa memakai data di GPU) dan ditambahkan ke list. Di akhir, `torch.stack` menggabungkan semuanya
  menjadi satu tensor.
- Ini hanya salah satu cara membuat prediksi dan memvisualisasikannya.

## Sampel acak dari data uji

```python
import random
random.seed(42)

test_samples = []
test_labels = []
for sample, label in random.sample(list(test_data), k=9):
    test_samples.append(sample)
    test_labels.append(label)

# Bentuk sampel pertama
test_samples[0].shape
```

```text title="Output"
torch.Size([1, 28, 28])
```

Perhatikan bahwa kita memakai `test_data` (dataset), bukan `test_dataloader`. Setiap elemen dataset adalah tuple `(gambar, label)`; label
berupa bilangan bulat. Kita ambil sembilan sampel (jumlah ini bebas, tetapi sembilan cocok untuk grafik 3 × 3 nanti), dan label aslinya disimpan
agar prediksi bisa dibandingkan dengan kebenarannya.

Untuk melihat satu sampel:

```python
plt.imshow(test_samples[0].squeeze(), cmap="gray")
plt.title(class_names[test_labels[0]]);
```

Hasilnya gambar sampel pertama (pada percobaan ini sepatu hak tinggi), dengan judul nama kelasnya dari `class_names`. Seed 42 membuat sampel
yang terambil sama denganmu. Hapus seed jika ingin benar-benar acak.

## Membuat prediksi

```python
pred_probs = make_predictions(model=model_2,
                              data=test_samples)

# Dua probabilitas prediksi pertama
pred_probs[:2]
```

Ini memberi sepuluh probabilitas (satu per kelas) untuk tiap sampel. Isi angkanya bergantung pada model yang dilatih.

Mengambil sampel acak dari data uji lalu memprediksinya berkali-kali adalah kebiasaan yang bagus untuk memahami apa yang dilakukan model. Bukan hanya
di awal masalah kita harus "menyatu dengan data"; setelah training pun kita perlu menyatu dengan prediksi model pada data.

## Probabilitas menjadi label

Label asli (`test_labels`) berupa bilangan bulat, jadi kita tidak bisa membandingkannya langsung dengan probabilitas. Ubah probabilitas menjadi label dengan
`argmax`, yaitu indeks dari probabilitas terbesar:

```python
pred_classes = pred_probs.argmax(dim=1)
pred_classes
```

Hasilnya tensor berisi sembilan label kelas, dalam format yang sama dengan `test_labels`. Sub-bab berikutnya memplot prediksi dan label asli untuk dibandingkan.

## Ringkasan

- `make_predictions` mengubah logit menjadi probabilitas dengan softmax, dan memindahkan hasilnya ke CPU.
- Ambil sampel acak dari `test_data` beserta label aslinya.
- `argmax(dim=1)` mengubah probabilitas prediksi menjadi label kelas.
