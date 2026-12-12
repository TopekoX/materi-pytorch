# Train dengan Writer

## Learning objectives

- Menambahkan parameter `writer` ke fungsi `train`.
- Menjaga fungsi tetap berjalan tanpa writer.

Sebelumnya `train` hanya bisa melacak ke satu writer yang ditentukan di luar fungsi. Untuk banyak eksperimen, writer harus bisa dioper tiap kali `train` dipanggil.

Kita tetap mengimpor dependensi dari `engine.py` (`train_step`, `test_step`, `tqdm`, dan lainnya) dan menyalin seluruh fungsi `train` ke notebook. Perubahannya kecil:

```python
from torch.utils.tensorboard import SummaryWriter

def train(model: torch.nn.Module,
          train_dataloader: torch.utils.data.DataLoader,
          test_dataloader: torch.utils.data.DataLoader,
          optimizer: torch.optim.Optimizer,
          loss_fn: torch.nn.Module,
          epochs: int,
          device: torch.device,
          writer: torch.utils.tensorboard.writer.SummaryWriter = None  # <-- baru
          ) -> Dict[str, List]:
    ...
    for epoch in tqdm(range(epochs)):
        train_loss, train_acc = train_step(...)
        test_loss, test_acc = test_step(...)

        # ... cetak hasil dan simpan ke dictionary results ...

        # Gunakan writer jika ada
        if writer:
            writer.add_scalars(main_tag="Loss",
                               tag_scalar_dict={"train_loss": train_loss,
                                                "test_loss": test_loss},
                               global_step=epoch)
            writer.add_scalars(main_tag="Accuracy",
                               tag_scalar_dict={"train_acc": train_acc,
                                                "test_acc": test_acc},
                               global_step=epoch)
            writer.add_graph(model=model,
                             input_to_model=torch.randn(32, 3, 224, 224).to(device))
            writer.close()
        else:
            pass

    return results
```

- Parameter `writer` bernilai bawaan `None`. Jika tidak diberikan, `train` bekerja seperti biasa (hanya mengembalikan dictionary).
- Jika diberikan, nilai ditulis ke writer tersebut. Writer-nya boleh hasil `create_writer`, sehingga tiap eksperimen punya folder sendiri.
- Fungsi tidak memanggil `create_writer` sendiri; ia hanya perlu bisa memakai writer yang diberikan.

Dengan ini kita siap menyusun serangkaian eksperimen.

**Tantangan (jika ingin lompat ke depan):** siapkan dua eksperimen dengan EfficientNet_B0 dan data pizza, steak, sushi: satu model dilatih lima epoch dan satu lagi sepuluh epoch. Bisa dibuat dengan
list nilai epoch dan loop `for` yang memanggil `train` untuk tiap nilainya.

## Ringkasan

- Tambahkan parameter `writer` (bawaan `None`) agar `train` fleksibel.
- `if writer:` mencatat ke TensorBoard; jika tidak, fungsi tetap berjalan normal.
- Writer dibuat di luar dengan `create_writer`, satu per eksperimen.
