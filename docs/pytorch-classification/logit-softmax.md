# Logit ke Softmax

## Learning objectives

- Melihat keluaran mentah model multiclass (logit) dan bentuknya.
- Mengubah logit menjadi probabilitas dengan softmax.
- Mengubah probabilitas menjadi label dengan `argmax`.

![Dari logit ke label](../assets/images/logits-to-labels.svg)

## Forward pass awal

Mari lewatkan data uji ke model:

```python
model_4.eval()
with torch.inference_mode():
    y_logits = model_4(X_blob_test.to(device))

y_logits[:10]
```

Jika data tidak dipindah dengan `.to(device)`, muncul error:

```
RuntimeError: Expected all tensors to be on the same device
```

Model ada di GPU (`cuda`) sedangkan data masih di CPU. Perhatikan juga bentuknya: untuk **satu** sampel, kini ada
**empat** angka, karena `out_features=4`. Itulah **logit**, keluaran mentah model.

## Ke probabilitas dan label

Untuk mengevaluasi dan melatih model, logit harus diubah menjadi probabilitas prediksi, lalu menjadi label prediksi.
Pada klasifikasi biner kita memakai sigmoid. Pada multiclass, ini dua perbedaan utamanya:

| | Biner | Multiclass |
| --- | --- | --- |
| Aktivasi output | sigmoid | **softmax** |
| Loss | binary cross entropy | **cross entropy** |

Dibutuhkan sedikit latihan untuk menghafalnya. Tabel arsitektur membantu mengingat.

### Softmax

```python
y_pred_probs = torch.softmax(y_logits, dim=1)

print(y_logits[:5])
print(y_pred_probs[:5])
```

`dim=1` berarti softmax dihitung sepanjang dimensi kedua (di antara keempat kelas pada tiap sampel).

Beberapa hal yang bisa diamati pada `y_pred_probs`:

- Tidak ada nilai yang negatif.
- Jumlah probabilitas per sampel adalah 1 (`torch.sum(y_pred_probs[0])`).
- Setiap angka menyatakan seberapa yakin model bahwa sampel termasuk kelas ke-0, 1, 2, atau 3.

Cara kerja softmax: eksponen setiap elemen dibagi jumlah eksponen semua elemen, yaitu
`exp(x_i) / sum(exp(x))`. Seperti ReLU dan sigmoid sebelumnya, ini bisa kamu tiru sendiri dengan `torch.exp` dan `torch.sum`.

### Argmax

Indeks dengan nilai terbesar adalah kelas prediksi:

```python
torch.max(y_pred_probs[0])      # nilai probabilitas terbesar sampel pertama
torch.argmax(y_pred_probs[0])   # indeks kelas dengan nilai terbesar

y_preds = torch.argmax(y_pred_probs, dim=1)
y_preds
```

`y_preds` kini berformat sama dengan `y_blob_test`. Banyak yang masih salah, karena model belum dilatih dan prediksinya
masih berasal dari angka acak. Setelah training, prediksi akan makin mendekati label sebenarnya.

## Alur lengkap

1. **Logit**: keluaran mentah model.
2. **Probabilitas prediksi**: `torch.softmax(logit, dim=1)`.
3. **Label prediksi**: `torch.argmax(probabilitas, dim=1)`.

## Ringkasan

- Model multiclass mengeluarkan satu logit per kelas untuk setiap sampel.
- Softmax mengubah logit menjadi probabilitas yang tidak negatif dan berjumlah 1.
- `argmax` mengambil indeks probabilitas terbesar sebagai label prediksi.
- Data dan model harus berada di device yang sama.
