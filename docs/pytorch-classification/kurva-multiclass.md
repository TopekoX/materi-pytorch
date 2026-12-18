# Grafik Loss dan Akurasi

## Learning objectives

- Mencatat loss dan akurasi setiap epoch ke dalam list.
- Membuat grafik loss dan akurasi untuk data latih dan data uji.
- Membaca grafik untuk menilai apakah model belajar.

Training loop sebelumnya hanya mencetak angka setiap 10 epoch. Angka itu sulit dibandingkan sekilas. Dengan **grafik**,
kita bisa melihat seluruh proses belajar dalam satu gambar: apakah loss terus turun, apakah akurasi naik, dan apakah
data latih dan data uji bergerak searah.

!!! info "Tentang output"
    Output dan grafik di halaman ini berasal dari menjalankan "Kode lengkap" di bagian bawah, memakai GPU dan PyTorch 2.15.
    Angka acak (bobot, logit, loss, akurasi) bisa sedikit berbeda di lingkunganmu.

## Mencatat nilai setiap epoch

Idenya sederhana: siapkan beberapa **list kosong** sebelum training, lalu di akhir setiap epoch tambahkan nilai loss dan
akurasi ke list itu (`append`). Setelah training selesai, list tersebut tinggal digambar.

```python
epoch_count = []
train_loss_values = []
test_loss_values = []
train_acc_values = []
test_acc_values = []
```

Di dalam training loop, setelah bagian testing selesai, tambahkan:

```python
    epoch_count.append(epoch)
    train_loss_values.append(loss.item())
    test_loss_values.append(test_loss.item())
    train_acc_values.append(acc)
    test_acc_values.append(test_acc)
```

Catatan:

- `loss` dan `test_loss` adalah **tensor**. Kita ambil angka Python biasa dengan `.item()` supaya list tidak menyimpan
  tensor (yang masih terhubung ke GPU dan graf komputasi) dan mudah digambar oleh Matplotlib.
- `acc` dan `test_acc` sudah berupa angka biasa, karena fungsi `accuracy_fn` memakai `.item()`.
- Kita mencatat **setiap epoch**, bukan hanya setiap 10 epoch seperti pada `print`, agar kurvanya mulus.

## Menggambar grafiknya

Dua grafik berdampingan: kiri untuk loss, kanan untuk akurasi. Masing-masing berisi kurva data latih dan data uji.

```python
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(epoch_count, train_loss_values, label="Train loss")
plt.plot(epoch_count, test_loss_values, label="Test loss")
plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epoch_count, train_acc_values, label="Train accuracy")
plt.plot(epoch_count, test_acc_values, label="Test accuracy")
plt.title("Akurasi")
plt.xlabel("Epoch")
plt.ylabel("Akurasi (%)")
plt.legend()

plt.tight_layout()
plt.show()
```

`plt.subplot(1, 2, 1)` berarti: satu baris, dua kolom, gambar di posisi pertama. `plt.subplot(1, 2, 2)` memakai posisi
kedua. `plt.tight_layout()` merapikan jarak agar judul dan label tidak saling menimpa.

![Grafik loss (kiri) dan akurasi (kanan) pada data latih dan data uji selama 100 epoch](../assets/images/output-kurva-multiclass-1.png)

## Cara membaca grafiknya

**Grafik loss (kiri)**

- Kedua kurva **turun tajam di awal**, lalu melandai. Pada epoch 0, loss latih sekitar 1.04; di epoch terakhir sekitar
  0.03.
- Kurva latih dan uji **berdekatan dan searah**. Artinya model belajar pola yang berlaku umum, bukan sekadar menghafal
  data latih. Jika kurva uji mulai naik sementara kurva latih terus turun, itu tanda *overfitting*.
- Makin landai kurvanya, makin sedikit yang bisa diperbaiki lagi. Melatih lebih dari 100 epoch pada model ini tidak
  akan memberi banyak perubahan.

**Grafik akurasi (kanan)**

- Akurasi **melonjak** dalam beberapa epoch pertama, lalu mendatar di sekitar 99%.
- Garis akurasi berbentuk "tangga" kecil, bukan mulus, karena akurasi dihitung dari jumlah tebakan benar yang berupa
  bilangan bulat. Satu titik yang berpindah kelas sudah mengubah angkanya.

!!! question "Mengapa akurasi uji sudah tinggi di epoch 0?"
    Di epoch 0, akurasi latih sekitar 65% sedangkan akurasi uji sekitar 95%. Penyebabnya urutan di dalam loop: nilai
    **latih** dihitung dari forward pass *sebelum* `optimizer.step()`, sedangkan nilai **uji** dihitung *sesudahnya*.
    Jadi nilai uji pada epoch 0 sudah memperhitungkan satu kali pembaruan bobot.

Loss uji yang sedikit lebih kecil daripada loss latih juga wajar pada data yang kecil seperti ini (200 sampel uji).
Yang penting adalah arah dan bentuk kedua kurva.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan. `torch.manual_seed(42)` ditambahkan
sebelum model dibuat agar hasilnya bisa diulang.

```python
import torch
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

# Hyperparameter pembuatan data
NUM_CLASSES = 4
NUM_FEATURES = 2
RANDOM_SEED = 42

# 1. Buat data multiclass
X_blob, y_blob = make_blobs(n_samples=1000,
                            n_features=NUM_FEATURES,
                            centers=NUM_CLASSES,
                            cluster_std=1.5,  # sebaran gugus
                            random_state=RANDOM_SEED)

# 2. Ubah menjadi tensor
X_blob = torch.from_numpy(X_blob).type(torch.float)
y_blob = torch.from_numpy(y_blob).type(torch.LongTensor)

# 3. Bagi menjadi data latih dan uji
X_blob_train, X_blob_test, y_blob_train, y_blob_test = train_test_split(X_blob,
                                                                        y_blob,
                                                                        test_size=0.2,
                                                                        random_state=RANDOM_SEED)

# 4. Visualisasi
plt.figure(figsize=(10, 7))
plt.scatter(X_blob[:, 0], X_blob[:, 1], c=y_blob, cmap=plt.cm.RdYlBu);
plt.show()

device = "cuda" if torch.cuda.is_available() else "cpu"
device

def accuracy_fn(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()
    acc = (correct / len(y_pred)) * 100
    return acc

torch.manual_seed(42)
torch.cuda.manual_seed(42)

from torch import nn

class BlobModel(nn.Module):
    def __init__(self, input_features, output_features, hidden_units=8):
        """Menginisialisasi model klasifikasi multiclass.

        Args:
            input_features (int): Jumlah fitur input model.
            output_features (int): Jumlah fitur output (jumlah kelas).
            hidden_units (int): Jumlah hidden unit antar layer, bawaan 8.
        """
        super().__init__()
        self.linear_layer_stack = nn.Sequential(
            nn.Linear(in_features=input_features, out_features=hidden_units),
            # nn.ReLU(),  # bisa disisipkan di antara layer (apakah data ini perlu?)
            nn.Linear(in_features=hidden_units, out_features=hidden_units),
            # nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=output_features)
        )

    def forward(self, x):
        return self.linear_layer_stack(x)

model_4 = BlobModel(input_features=2,
                    output_features=4,
                    hidden_units=8).to(device)
model_4

# Loss function untuk klasifikasi multiclass
loss_fn = nn.CrossEntropyLoss()

# Optimizer untuk klasifikasi multiclass
optimizer = torch.optim.SGD(params=model_4.parameters(),
                            lr=0.1)

torch.manual_seed(42)
torch.cuda.manual_seed(42)

epochs = 100

# Wadah untuk mencatat nilai setiap epoch
epoch_count = []
train_loss_values = []
test_loss_values = []
train_acc_values = []
test_acc_values = []

# Pindahkan data ke device target
X_blob_train, y_blob_train = X_blob_train.to(device), y_blob_train.to(device)
X_blob_test, y_blob_test = X_blob_test.to(device), y_blob_test.to(device)

for epoch in range(epochs):
    ### Training
    model_4.train()

    # 1. Forward pass
    y_logits = model_4(X_blob_train)
    y_pred = torch.softmax(y_logits, dim=1).argmax(dim=1)

    # 2. Loss dan akurasi
    loss = loss_fn(y_logits, y_blob_train)   # CrossEntropyLoss meminta logit
    acc = accuracy_fn(y_true=y_blob_train, y_pred=y_pred)

    # 3. Zero grad
    optimizer.zero_grad()

    # 4. Backpropagation
    loss.backward()

    # 5. Optimizer step
    optimizer.step()

    ### Testing
    model_4.eval()
    with torch.inference_mode():
        test_logits = model_4(X_blob_test)
        test_pred = torch.softmax(test_logits, dim=1).argmax(dim=1)

        test_loss = loss_fn(test_logits, y_blob_test)
        test_acc = accuracy_fn(y_true=y_blob_test, y_pred=test_pred)

    # Catat nilai epoch ini
    epoch_count.append(epoch)
    train_loss_values.append(loss.item())
    test_loss_values.append(test_loss.item())
    train_acc_values.append(acc)
    test_acc_values.append(test_acc)

    # Cetak setiap 10 epoch
    if epoch % 10 == 0:
        print(f"Epoch: {epoch} | Loss: {loss:.4f}, Acc: {acc:.2f}% | Test loss: {test_loss:.4f}, Test acc: {test_acc:.2f}%")

# Grafik loss dan akurasi
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(epoch_count, train_loss_values, label="Train loss")
plt.plot(epoch_count, test_loss_values, label="Test loss")
plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epoch_count, train_acc_values, label="Train accuracy")
plt.plot(epoch_count, test_acc_values, label="Test accuracy")
plt.title("Akurasi")
plt.xlabel("Epoch")
plt.ylabel("Akurasi (%)")
plt.legend()

plt.tight_layout()
plt.show()
```

## Ringkasan

- Catat loss dan akurasi setiap epoch ke dalam list, lalu gambar dengan `plt.plot`.
- Gunakan `.item()` agar yang disimpan adalah angka biasa, bukan tensor.
- Grafik loss yang turun dan melandai, dengan kurva latih dan uji berdekatan, menandakan model belajar dengan baik.
- Akurasi berbentuk tangga karena dihitung dari jumlah tebakan benar.
