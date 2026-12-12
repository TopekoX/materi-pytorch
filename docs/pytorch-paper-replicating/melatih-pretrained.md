# Melatih ViT Pre-trained

## Learning objectives

- Melatih head ViT pre-trained.
- Membandingkannya dengan ViT dari nol.

## Kode training

```python
from going_modular.going_modular import engine

optimizer = torch.optim.Adam(params=pretrained_vit.parameters(), lr=1e-3)
loss_fn = torch.nn.CrossEntropyLoss()

set_seeds()
pretrained_vit_results = engine.train(model=pretrained_vit,
                                      train_dataloader=train_dataloader_pretrained,
                                      test_dataloader=test_dataloader_pretrained,
                                      optimizer=optimizer,
                                      loss_fn=loss_fn,
                                      epochs=10,
                                      device=device)
```

Walaupun `parameters()` menyebut semua bobot, yang dibekukan tidak diperbarui. Hanya head yang belajar.

## Hasilnya

Angkanya bervariasi, tetapi sebagai gambaran:

| | ViT dari nol | ViT pre-trained |
|---|---|---|
| Akurasi data uji | sekitar seperempat | sudah di atas 90% |
| Waktu per epoch | lebih lama | lebih cepat |

```python
plot_loss_curves(pretrained_vit_results)
```

Kali ini loss turun dan akurasi naik, arah yang diinginkan. Belum sempurna, tetapi jauh lebih baik. Cara termudah meningkatkannya tetap **menambah data**.

!!! tip "Kekuatan transfer learning"
    Membangun ViT memakan satu bab penuh, sedangkan memakai versi pre-trained cukup sekitar 20 baris kode dengan hasil jauh lebih baik.
    Ilmu membangunnya tetap berguna: kamu jadi paham isi model yang kamu pakai.

## Sumber model pre-trained lain

- Pustaka domain PyTorch seperti `torchvision`.
- Hugging Face Hub (ada dataset juga).
- `timm` (PyTorch Image Models) di GitHub.
- Papers with Code.

## Latihan

Coba weights **SWAG** untuk ViT di `torchvision`, lalu baca cara weights itu dibuat.

## Ringkasan

- Pada data kecil, ViT pre-trained jauh mengungguli ViT dari nol.
