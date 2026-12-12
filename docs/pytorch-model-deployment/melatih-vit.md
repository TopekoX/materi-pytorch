# Melatih ViT

## Learning objectives

- Membuat DataLoader dengan transform ViT.
- Melatih ViT dengan pengaturan yang sama seperti EffNetB2.

## DataLoader

Kodenya hampir sama, hanya transformnya diganti:

```python
from going_modular.going_modular import data_setup

train_dataloader_vit, test_dataloader_vit, class_names = data_setup.create_dataloaders(train_dir=train_dir,
                                                                                       test_dir=test_dir,
                                                                                       transform=vit_transforms,
                                                                                       batch_size=32)
```

Jumlah batch dan `class_names` sama seperti sebelumnya; yang berbeda adalah cara gambarnya diolah.

## Training

```python
from going_modular.going_modular import engine

optimizer = torch.optim.Adam(params=vit.parameters(),
                             lr=1e-3)
loss_fn = torch.nn.CrossEntropyLoss()

set_seeds()
vit_results = engine.train(model=vit,
                           train_dataloader=train_dataloader_vit,
                           test_dataloader=test_dataloader_vit,
                           epochs=10,
                           optimizer=optimizer,
                           loss_fn=loss_fn,
                           device=device)
```

Jumlah epoch, optimizer, learning rate, dan fungsi loss sengaja **sama** agar perbandingannya adil. Akurasi test mencapai kira-kira **98,5%**.

## Kurva loss

```python
from helper_functions import plot_loss_curves

plot_loss_curves(vit_results)
```

Kurvanya terlihat seperti contoh di buku teks. Loss training sedikit di atas loss test, sehingga melatih lebih lama (misalnya 20 epoch) atau menambah data augmentation
mungkin masih memperbaiki hasil. Penjelasan bentuk kurva ideal ada di bab Custom Datasets.

## Ringkasan

- ViT dilatih dengan resep yang sama.
- Akurasinya sedikit di atas EffNetB2.
