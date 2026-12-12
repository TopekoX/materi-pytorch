# Kode Eksperimen

## Learning objectives

- Menyusun daftar model, jumlah epoch, dan DataLoader untuk eksperimen.
- Menulis loop bersarang yang menjalankan semua kombinasi.
- Menyimpan tiap model terlatih ke file.

Semua bagian sudah siap: fungsi untuk menyimpan hasil ke file, dataset berbeda, DataLoader berbeda, dan feature extractor berbeda. Kini kita gabungkan.

## Daftar eksperimen

Kita memakai satu instance model **baru** per eksperimen supaya tiap eksperimen mulai dari titik awal yang sama. Karena itu tadi kita membuat fungsi pembuat model.

```python
# 1. Daftar epoch
num_epochs = [5, 10]

# 2. Daftar nama model (dibuat lewat fungsi pembuat model)
models = ["effnetb0", "effnetb2"]

# 3. Dictionary DataLoader latih
train_dataloaders = {"data_10_percent": train_dataloader_10_percent,
                     "data_20_percent": train_dataloader_20_percent}
```

Ada cara lain yang lebih elegan untuk eksperimen yang banyak, tetapi loop atas list dan dictionary paling mudah dipahami untuk delapan eksperimen. Tiap tombol (epoch, model, data) membentuk
kombinasi yang sama seperti tabel pada rencana eksperimen.

## Loop eksperimen

```python
from going_modular.going_modular.utils import save_model

# 1. Atur seed dan penghitung eksperimen
set_seeds(seed=42)
experiment_number = 0

# 2. Loop DataLoader latih (key = nama, value = DataLoader)
for dataloader_name, train_dataloader in train_dataloaders.items():

    # 3. Loop jumlah epoch
    for epochs in num_epochs:

        # 4. Loop nama model
        for model_name in models:

            # 5. Cetak info
            experiment_number += 1
            print(f"[INFO] Experiment number: {experiment_number}")
            print(f"[INFO] Model: {model_name}")
            print(f"[INFO] DataLoader: {dataloader_name}")
            print(f"[INFO] Number of epochs: {epochs}")

            # 6. Buat model baru
            if model_name == "effnetb0":
                model = create_effnetb0()
            else:
                model = create_effnetb2()

            # 7. Loss function dan optimizer baru untuk tiap model
            loss_fn = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(params=model.parameters(), lr=0.001)

            # 8. Latih dan lacak dengan writer baru
            train(model=model,
                  train_dataloader=train_dataloader,
                  test_dataloader=test_dataloader,
                  optimizer=optimizer,
                  loss_fn=loss_fn,
                  epochs=epochs,
                  device=device,
                  writer=create_writer(experiment_name=dataloader_name,
                                       model_name=model_name,
                                       extra=f"{epochs}_epochs"))

            # 9. Simpan model ke file agar bisa dimuat nanti
            save_filepath = f"07_{model_name}_{dataloader_name}_{epochs}_epochs.pth"
            save_model(model=model,
                       target_dir="models",
                       model_name=save_filepath)
            print("-" * 50 + "\n")
```

Hal-hal penting:

- **Model, loss, dan optimizer baru tiap eksperimen**, agar setiap eksperimen mulai dari titik awal yang sama.
- **`create_writer` dipanggil di dalam loop**, sehingga tiap eksperimen disimpan ke folder berbeda, misalnya `data_10_percent/effnetb0/5_epochs`.
- Kita memakai `train` yang sudah kita ubah di notebook (bukan `engine.train`), karena versi ini punya parameter `writer`. Jika diinginkan, perubahan itu bisa disimpan ke `engine.py`.
- Model disimpan dengan `save_model` dari `utils.py` (bab Going Modular). Jika hanya dijalankan tanpa disimpan, model terbaik akan hilang dan tidak bisa dimuat lagi.
- Optimizer di sini selalu Adam dengan learning rate 0,001. Learning rate atau optimizer bisa dijadikan "kolom" baru untuk eksperimen berikutnya.
- Bisa ditambahkan `assert` untuk memastikan `model_name` salah satu dari dua nama itu (latihan tambahan).
- Tambahkan `%%time` di awal sel untuk melihat lama eksekusi seluruh eksperimen.

Jika sudah menulis semuanya, coba jalankan sendiri. Kita jalankan bersama di sub-bab berikutnya.

## Ringkasan

- Daftar `num_epochs`, `models`, dan dictionary `train_dataloaders` membentuk 8 kombinasi.
- Model, loss, optimizer, dan writer dibuat baru di tiap iterasi.
- Setiap model terlatih disimpan dengan `save_model` agar bisa dimuat kembali.
