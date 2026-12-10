# Fungsi Evaluasi

## Learning objectives

- Membuat fungsi yang mengevaluasi model apa pun dan mengembalikan hasilnya dalam `dict`.
- Memahami mengapa kode yang diulang sebaiknya dijadikan fungsi.
- Mendapatkan hasil `model_0` pada data uji.

Setelah training, kita ingin membuat prediksi dan mengevaluasi model. Karena kita akan membangun beberapa model (`model_0`,
`model_1`, `model_2`, dan seterusnya), kita buat **fungsi** yang menerima model, lalu mengembalikan hasilnya. Hasilnya nanti bisa
dibandingkan. Prinsipnya: jika sebuah kode akan ditulis berulang, jadikan fungsi. (Training dan testing loop pun nanti akan
dibuat menjadi fungsi.)

## Fungsinya

```python
def eval_model(model: torch.nn.Module,
               data_loader: torch.utils.data.DataLoader,
               loss_fn: torch.nn.Module,
               accuracy_fn):
    """Mengembalikan dictionary berisi hasil model yang memprediksi pada data_loader."""
    loss, acc = 0, 0
    with torch.inference_mode():
        for X, y in tqdm(data_loader):
            # Forward pass
            y_pred = model(X)

            # Akumulasikan loss dan akurasi per batch
            loss += loss_fn(y_pred, y)
            acc += accuracy_fn(y_true=y,
                               y_pred=y_pred.argmax(dim=1))

        # Rata-ratakan loss dan akurasi per batch
        loss /= len(data_loader)
        acc /= len(data_loader)

    return {"model_name": model.__class__.__name__,  # hanya jika model dibuat dari class
            "model_loss": loss.item(),
            "model_acc": acc}
```

Penjelasan:

- Fungsi ini sama dengan testing loop sebelumnya, tetapi dibuat umum: model, `DataLoader`, loss function, dan fungsi akurasi
  diberikan lewat parameter, jadi bisa dipakai dengan hampir semua model dan data loader. (Fungsi akurasi pun kita berikan
  sebagai parameter.)
- Keluaran mentah model adalah logit. Untuk mendapat label, kita ambil `argmax(dim=1)` (tanpa langkah softmax pun indeks logit
  terbesar sama).
- Hasilnya `dict`. Nama model diambil dari nama class-nya lewat `model.__class__.__name__`. Ini hanya berfungsi bila model dibuat dari
  class, jadi pastikan tiap model punya nama class berbeda jika ingin memakai cara ini.
- `loss.item()` mengubah loss menjadi satu angka. Akurasi sudah berupa angka biasa.
- Fungsi seperti ini bebas kamu buat sendiri sesuai kebutuhan model dan datamu. Ini hanya salah satu contoh.

## Memakainya

```python
model_0_results = eval_model(model=model_0,
                             data_loader=test_dataloader,
                             loss_fn=loss_fn,
                             accuracy_fn=accuracy_fn)
model_0_results
```

Hasilnya sebuah `dict` dengan kunci `model_name` (`'FashionMNISTModelV0'`), `model_loss`, dan `model_acc` (nilai pada data uji).
Pada percobaan di sini akurasinya sekitar 83% dan loss sekitar 0,47. Nilaimu bisa sedikit berbeda, tetapi harus di kisaran yang
sama.

Kita bisa memakai ulang dictionary ini nanti: jika ada `model_1_results` dan `model_2_results`, semuanya bisa dibandingkan.

## Ringkasan

- `eval_model` menerima model, data loader, loss function, dan fungsi akurasi, lalu mengembalikan `dict` hasilnya.
- Kode yang ditulis berulang sebaiknya dijadikan fungsi.
- Dictionary hasil memudahkan membandingkan beberapa model.
