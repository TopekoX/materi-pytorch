# Isi Model

## Learning objectives

- Membuat instance dari model dan memeriksa parameternya dengan `parameters()`.
- Melihat parameter berlabel lewat `state_dict()`.
- Membedakan `parameters()`, `named_parameters()`, dan `state_dict()`.
- Memakai `torch.manual_seed` agar nilai acak bisa diulang.

Setelah model dibuat, mari lihat isinya. Kamu mungkin bisa menebak: ada `weights` dan `bias` yang kita
definisikan di constructor.

## Membuat instance

Karena parameter model dibuat dengan `torch.randn`, nilainya berbeda setiap kali model dibuat. Agar hasilnya
bisa diulang, atur *random seed* lebih dulu:

```python
torch.manual_seed(42)

# Buat instance dari model (subclass dari nn.Module)
model_0 = LinearRegressionModel()
```

Model diberi nama `model_0` karena ia model pertama. Nanti akan ada banyak model, jadi diberi nomor.

## Parameter

```python
list(model_0.parameters())
```

```text title="Output"
[Parameter containing:
 tensor([0.3367], requires_grad=True),
 Parameter containing:
 tensor([0.1288], requires_grad=True)]
```

`parameters()` mengembalikan *generator*, jadi dibungkus `list()` agar bisa dilihat. Hasilnya dua tensor
bertanda `Parameter containing` dengan `requires_grad=True`. Nilainya acak, tetapi dengan seed yang sama kamu akan
mendapat nilai yang sama berulang kali.

### Mengapa seed penting

`torch.rand(1)` tanpa seed memberi nilai berbeda setiap kali dijalankan. Dengan `torch.manual_seed(42)` sebelum
memanggilnya, nilainya sama setiap kali. Jika seed dihapus, nilai awal model berubah lagi di setiap pembuatan.
Dengan seed, kamu seharusnya mendapat nilai yang mirip dengan yang ada di materi ini. Jika berbeda sedikit,
bisa jadi cara PyTorch menghitung seed sudah diperbarui.

### Apa yang dilakukan seed

Saat model dibuat, `__init__` mengisi `weights` dan `bias` dengan `torch.randn(...)`, yaitu angka acak. Tanpa seed,
angka awalnya berbeda setiap kali kode dijalankan. `torch.manual_seed(42)` mengunci pembangkit angka acak
PyTorch ke titik awal yang tetap. Angka yang dihasilkan tetap acak secara statistik, tetapi **urutannya selalu
sama** setiap kali dijalankan.

### Mengapa harus sebelum membuat instance

Seed hanya memengaruhi angka acak yang dibuat **setelah** seed dipasang. Parameter model baru diacak saat
`LinearRegressionModel()` dipanggil, jadi seed harus ada di atasnya:

```python
torch.manual_seed(42)               # kunci dulu
model_0 = LinearRegressionModel()   # baru angka acak dibuat
```

Jika urutannya dibalik, pembuatan model memakai angka acak yang belum terkunci, sehingga seed tidak
berpengaruh pada model itu. Seed juga berlaku untuk satu rangkaian angka acak. Jika setelah seed kamu memanggil
`torch.randn` lagi sebelum membuat model, panggilan itu ikut menghabiskan urutan angka acak, sehingga nilai
parameter model bergeser. Karena itu seed dipasang tepat sebelum model dibuat, dan dipasang lagi sebelum
model berikutnya.

### Manfaatnya

- **Hasil bisa diulang.** Kamu dan pembaca mendapat nilai awal yang sama, jadi angka di output bisa dibandingkan.
- **Perbandingan eksperimen adil.** Jika kamu mengubah `lr` dan hasilnya berubah, kamu tahu itu karena `lr`,
  bukan karena angka awal acaknya berbeda.
- **Debugging lebih mudah.** Masalah yang hanya muncul pada angka acak tertentu bisa direproduksi.

Angka `42` tidak punya arti khusus. Itu angka favorit yang populer di kalangan programmer. Angka lain, misalnya
`0` atau `1234`, sama bagusnya, hanya saja nilai acaknya berbeda.

## Parameter berlabel

Daftar tensor sulit dibaca karena tidak ada nama. Gunakan `state_dict()` untuk mendapat dictionary
parameter beserta namanya:

```python
model_0.state_dict()
```

```text title="Output"
OrderedDict([('weights', tensor([0.3367])), ('bias', tensor([0.1288]))])
```

Hasilnya berisi dua entri, `weights` dan `bias`, dengan nilai awal acak. Nama-namanya berasal dari atribut yang kita
buat di `__init__`.

## Perbedaan `parameters()` dan `state_dict()`

Dua cara tadi berisi nilai yang sama, tetapi bentuk dan fungsinya berbeda.

| | `parameters()` | `state_dict()` (parameter berlabel) |
|---|---|---|
| Bentuk | *generator* berisi objek `Parameter` | dictionary (`OrderedDict`) |
| Nama | tidak ada, hanya urutan | ada: `'weights'` dan `'bias'` |
| Isi tiap entri | `Parameter` dengan `requires_grad=True` | tensor biasa tanpa pelacakan gradien |
| Dilihat dengan | `list(model_0.parameters())` | `model_0.state_dict()` |
| Dipakai untuk | memberi parameter ke optimizer, misalnya `SGD(params=model_0.parameters(), ...)` | menyimpan dan memuat model |

Beberapa hal yang perlu diperhatikan:

- **`parameters()` tidak memberi nama.** Kita tidak bisa melihat tensor mana yang `weights` dan mana yang `bias`,
  hanya urutannya. Itu cukup untuk optimizer, yang hanya perlu tahu tensor mana yang harus diperbarui, tetapi sulit
  dibaca manusia.
- **`state_dict()` memberi nama pada setiap nilai.** Nama itu berasal dari atribut yang kita buat di `__init__`
  (`self.weights` dan `self.bias`). Nama inilah yang dipakai saat menyimpan dan memuat model dengan
  `load_state_dict()`, karena PyTorch mencocokkan nilai ke parameter lewat namanya.
- **`state_dict()` bisa memuat lebih banyak daripada `parameters()`.** Pada model yang punya layer seperti
  BatchNorm, `state_dict()` juga menyimpan nilai yang bukan parameter terlatih, misalnya statistik rata-rata
  berjalan. Di model sederhana ini keduanya kebetulan berisi hal yang sama.

### Jalan tengah: `named_parameters()`

`named_parameters()` mengembalikan pasangan (nama, `Parameter`), jadi bernama tetapi tetap berupa `Parameter`
yang masih punya `requires_grad`:

```python
for name, param in model_0.named_parameters():
    print(name, param.requires_grad)
```

```text title="Output"
weights True
bias True
```

## Mengapa ini penting

Tujuan kita adalah menulis kode yang membuat model melihat titik biru (data latih), lalu menyesuaikan
`weights` dan `bias` sedekat mungkin dengan `weight` dan `bias` yang dipakai membuat data (0.7 dan 0.3).
Makin dekat dua nilai itu, makin baik model memprediksi data.

Prinsip ini adalah fondasi deep learning: **mulai dari nilai acak, lalu gunakan gradient descent dan
backpropagation bersama data untuk menggeser nilai-nilai itu mendekati nilai ideal.** Di model sungguhan kita
biasanya tidak tahu nilai idealnya, tetapi di contoh sederhana ini kita tahu.

Model kita hanya punya dua parameter. Model masa depan bisa punya ribuan sampai jutaan, dan tentu kita tidak
akan menyesuaikannya satu per satu.

## Ringkasan

- `model_0 = LinearRegressionModel()` membuat instance model dengan parameter acak.
- `list(model_0.parameters())` menampilkan parameter, `model_0.state_dict()` menampilkannya lengkap dengan nama.
- `parameters()` tanpa nama dan dipakai optimizer, `state_dict()` bernama dan dipakai untuk simpan/muat, `named_parameters()` bernama dengan `requires_grad` tetap ada.
- `torch.manual_seed(42)` membuat nilai acak bisa diulang.
- Model dimulai dari nilai acak lalu digeser mendekati nilai ideal.
