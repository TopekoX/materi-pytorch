# Melatih Model 0

## Learning objectives

- Melatih baseline TinyVGG pada dataset kustom dengan fungsi `train`.
- Membaca akurasi dalam konteks akurasi tebakan acak.
- Mengenal cara-cara memperbaiki model.

Sesuai alur kerja PyTorch: kita sudah menyiapkan data, membangun model, dan membuat training loop (lewat fungsi). Yang tersisa: membuat instance model, memilih loss function dan
optimizer, lalu memberikannya ke fungsi `train`.

## Seed

```python
# Atur seed acak
torch.manual_seed(42)
torch.cuda.manual_seed(42)

# Jumlah epoch
NUM_EPOCHS = 5
```

Seed dipakai untuk tujuan pendidikan, agar angkamu dan angka di layar sedekat mungkin. Dalam praktik, seed acak sering tidak dipakai, karena kita ingin performa model serupa
**apa pun seed-nya**. Idealnya, apa pun seed-nya, model bergerak ke arah yang sama.

Kita latih lima epoch. Saat pertama melatih model, buat eksperimen tetap singkat. Nanti bisa dicoba 10 atau 20 epoch, atau mengubah learning rate.

## Model, loss, dan optimizer

```python
# Buat instance TinyVGG (model_0)
model_0 = TinyVGG(input_shape=3,                     # jumlah kanal warna (RGB)
                  hidden_units=10,                   # sama seperti CNN Explainer
                  output_shape=len(train_data.classes)).to(device)

# Loss function dan optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(params=model_0.parameters(),
                             lr=0.001)
```

- `input_shape=3` karena gambar berwarna. (Pada bab sebelumnya kita memakai 1 untuk gambar grayscale.)
- `output_shape=len(train_data.classes)`: jumlah kelas pada dataset latih.
- Loss function: `nn.CrossEntropyLoss`, karena klasifikasi multiclass.
- Optimizer: kali ini kita ganti dengan **Adam**. Optimizer adalah salah satu hyperparameter yang bisa kamu atur sendiri. Learning rate bawaan Adam adalah `0.001` (10 pangkat -3).
  Variabel di PyTorch seperti optimizer sering punya nilai bawaan yang baik untuk banyak masalah, jadi kita pakai nilai bawaan. Silakan bereksperimen dengan nilai lain.

## Melatih

```python
from timeit import default_timer as timer
start_time = timer()

# Latih model_0 dengan fungsi train
model_0_results = train(model=model_0,
                        train_dataloader=train_dataloader_simple,
                        test_dataloader=test_dataloader_simple,
                        optimizer=optimizer,
                        loss_fn=loss_fn,
                        epochs=NUM_EPOCHS)

end_time = timer()
print(f"Total training time: {end_time - start_time:.3f} seconds")
```

- `train_dataloader_simple` dan `test_dataloader_simple` dipakai karena model ini tidak memakai data augmentation.
- Waktu dihitung dengan `timer()` (kita sederhanakan di bab ini dengan hanya mencetak selisih waktunya, tiga desimal).
- Jika muncul error nama parameter (misalnya fungsi menerima `train_dataloader`, bukan `train_data`), perbaiki sesuai nama pada definisi fungsi.

Progress bar muncul dan model berlatih cukup cepat. Angka persisnya bergantung pada lingkungan, tetapi polanya: pada percobaan ini, akurasi latih sekitar 40% dan akurasi uji
sekitar 50%.

## Membaca akurasi

Apa artinya? Sekitar 50% prediksi benar. Tetapi kita hanya punya **tiga kelas**. Bahkan jika model hanya menebak, ia benar sekitar **33%** dari waktu. Bahkan jika kamu menebak "pizza" setiap kali,
kamu mendapat akurasi baseline 33%. Jadi model kita belum jauh lebih baik daripada tebakan. Kita ingin angka itu lebih tinggi, dan mungkin akan begitu jika dilatih lebih lama.

## Cara memperbaiki model

Di bab PyTorch Workflow dan Classification kita sudah membahas cara memperbaiki model. Beberapa hal yang bisa dicoba (tiga yang pertama bisa dicoba dengan cepat):

- **Menambah layer.** TinyVGG kita hanya memakai dua blok konvolusi; coba tambah blok ketiga.
- **Menambah hidden unit.** Sekarang 10; coba dua kali lipat.
- **Melatih lebih lama.** Sekarang 5 epoch; coba 10, lalu 20.
- Mengganti fungsi aktivasi (mungkin ReLU bukan yang terbaik untuk kasus ini).
- Mengubah learning rate (0,001 untuk Adam adalah nilai bawaan; mungkin ada nilai lain yang lebih baik).
- Mengganti loss function. Pada kasus kita ini kemungkinan tidak banyak membantu, karena cross entropy sudah baik untuk klasifikasi multiclass.

Silakan coba. Berikutnya, kita plot hasil `model_0_results` sebagai **kurva loss** untuk memeriksa bagaimana model berlatih.

## Ringkasan

- Baseline `model_0` dilatih dengan `train`, loss `CrossEntropyLoss`, dan optimizer Adam (lr 0,001) selama 5 epoch.
- Dengan tiga kelas, tebakan acak menghasilkan akurasi sekitar 33%, jadi akurasi sekitar 40% hingga 50% belum jauh dari baseline.
- Perbaikan yang bisa dicoba: lebih banyak layer, hidden unit, epoch, atau mengubah learning rate.
