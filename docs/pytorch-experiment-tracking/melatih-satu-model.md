# Melatih Satu Model

## Learning objectives

- Melatih satu model dengan fungsi `train` yang sudah menulis ke TensorBoard.
- Melihat isi folder `runs`.

Fungsi `train` yang sudah diubah ada di notebook (bukan di `engine.py`), jadi kita memanggilnya langsung sebagai `train`, bukan `engine.train`.

```python
# Atur seed, lalu latih (hasil juga ditulis ke runs/)
set_seeds()
results = train(model=model,
                train_dataloader=train_dataloader,
                test_dataloader=test_dataloader,
                optimizer=optimizer,
                loss_fn=loss_fn,
                epochs=5,
                device=device)
```

Selama training, setiap epoch mencetak loss dan akurasi seperti biasa. Angkanya bergantung pada lingkungan, tetapi polanya jelas: model feature extractor memberi hasil bagus.
Pada percobaan sumber, akurasi uji sekitar 85% pada awal dan mendekati 88% di akhir.

## Memeriksa folder runs

Di panel berkas, folder `runs` berisi folder bernama tanggal-waktu dan nama host, dan di dalamnya ada event file untuk akurasi dan loss, baik latih maupun uji.

!!! warning "Periksa label"
    Pada percobaan sumber, ada salah ketik: nilai akurasi uji tercatat dengan label yang salah, sehingga grafik tidak sesuai. Jika grafikmu terlihat janggal, periksa kunci
    `tag_scalar_dict` (`train_loss`, `test_loss`, `train_acc`, `test_acc`) di fungsi `train`, perbaiki, lalu jalankan ulang.

File-file di `runs` disimpan sebagai *events*. **Tantangan:** cari tahu cara melihatnya dengan TensorBoard dari dalam notebook (ada panduan menggunakan TensorBoard di notebook Colab di internet).

## Ringkasan

- Panggil `train(...)` yang sudah diubah; hasil tercatat di dictionary dan di folder `runs`.
- Event file di `runs` dibaca TensorBoard.
- Pastikan label scalar benar agar grafik tidak membingungkan.
