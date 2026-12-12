# TensorBoard dan Writer

## Learning objectives

- Mengenal TensorBoard dan kelas `SummaryWriter`.
- Menyiapkan loss function dan optimizer untuk satu eksperimen.
- Mengubah fungsi `train` agar menulis hasil ke TensorBoard.

Sebelum melacak banyak eksperimen, kita lihat dulu cara melacak **satu** eksperimen.

## Loss dan optimizer

```python
loss_fn = nn.CrossEntropyLoss()   # klasifikasi multiclass
optimizer = torch.optim.Adam(params=model.parameters(), lr=0.001)
```

## Apa itu TensorBoard?

TensorBoard adalah toolkit visualisasi (dari ekosistem TensorFlow, framework deep learning lain) yang memudahkan eksperimen machine learning. Fungsinya antara lain:

- melacak dan memvisualisasikan metrik seperti loss dan akurasi,
- memvisualisasikan graf model (operasi dan layer),
- melihat histogram bobot, bias, dan tensor lain seiring waktu,
- memproyeksikan embedding, serta menampilkan gambar, teks, dan audio.

Untuk berinteraksi dengannya dari PyTorch, kita memakai `SummaryWriter`:

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter()
```

`SummaryWriter` menulis entri ke **event file** di sebuah log directory, yang kemudian dibaca TensorBoard. Secara bawaan lokasinya `runs/<tanggal-waktu>_<nama-host>`; membuat `SummaryWriter()`
langsung membuat folder `runs` itu (di Colab, nama host berupa deretan angka).

Metode yang tersedia antara lain `add_scalar` (satu nilai), `add_scalars` (banyak nilai), `add_histogram`, `add_image`, `add_images`, `add_graph`, `add_video`, `add_audio`, dan `add_text`.
Scalar adalah satu angka, seperti nilai loss atau akurasi. Untuk kasus kita, `add_scalars` paling pas.

## Mengubah fungsi train

Fungsi `train` kita di `engine.py` memakai `train_step` dan `test_step`, dan menyimpan hasil di dictionary. Kita salin fungsi `train` ke notebook agar bisa diubah, dan impor `train_step`
serta `test_step` dari `engine` (dan dependensi lain seperti `tqdm`), supaya fungsi salinan tetap bisa memanggilnya.

Yang ditambahkan di dalam loop epoch, tepat setelah hasil dicatat ke dictionary:

```python
# Melacak eksperimen dengan SummaryWriter
writer.add_scalars(main_tag="Loss",
                   tag_scalar_dict={"train_loss": train_loss,
                                    "test_loss": test_loss},
                   global_step=epoch)

writer.add_scalars(main_tag="Accuracy",
                   tag_scalar_dict={"train_acc": train_acc,
                                    "test_acc": test_acc},
                   global_step=epoch)

# Melacak graf model
writer.add_graph(model=model,
                 input_to_model=torch.randn(32, 3, 224, 224).to(device))

# Tutup writer
writer.close()
```

- `main_tag` mengelompokkan grafik di TensorBoard, `tag_scalar_dict` berisi nilai-nilai yang dilacak.
- `global_step=epoch` mencatat nilai pada tiap epoch.
- `add_graph` menjalankan satu forward pass dengan tensor acak agar TensorBoard bisa menggambar komputasi model.
- `writer.close()` memberi tahu writer bahwa tidak ada lagi yang dilacak.

Semua ini hanya mencatat nilai ke file; hasilnya tetap bisa dilihat di dictionary `results`. Di sub-bab berikutnya fungsi ini dijalankan.

!!! note "Satu writer untuk sementara"
    Di versi ini `writer` dibuat di luar fungsi (di sel sebelumnya). Nanti kita ubah menjadi parameter agar tiap eksperimen punya writer sendiri.

## Ringkasan

- `SummaryWriter` menulis data ke event file di `runs/` yang dibaca TensorBoard.
- `add_scalars` melacak loss dan akurasi per epoch; `add_graph` melacak graf model.
- Fungsi `train` diubah agar menulis ke writer, sambil tetap mengembalikan dictionary hasil.
