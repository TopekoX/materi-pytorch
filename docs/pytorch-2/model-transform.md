# Model dan Transform

## Learning objectives

- Membuat ResNet50 pre-trained beserta transformasinya.
- Menghitung jumlah parameter model.

## Bobot dan transformasi

```python
# Bobot pre-trained dan transformasinya
model_weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 # bisa juga .DEFAULT
transforms = model_weights.transforms()

# Buat model
model = torchvision.models.resnet50(weights=model_weights)
```

**Transform** adalah langkah pra-pemrosesan gambar. Model pre-trained harus diberi data yang diolah **sama seperti saat ia dilatih**,
dan itulah sebabnya transformasi sudah dibundel bersama bobotnya.

## Menghitung parameter

```python
total_params = sum(
    param.numel() for param in model.parameters() # semua parameter
    # param.numel() for param in model.parameters() if param.requires_grad # hanya yang bisa dilatih
)

print(f"Total parameters of model: {total_params}")
```

```text title="Output"
Total parameters of model: 25557032
```

`numel()` (*number of elements*) menghitung banyaknya angka dalam satu tensor parameter. Hasilnya sekitar **25,5 juta parameter**.

Kenapa dihitung? Karena makin banyak parameter, makin banyak memory GPU yang terpakai, dan biasanya makin besar speedup **relatif** yang didapat.

## Jadikan fungsi

Model ini akan dibuat berkali-kali, jadi bungkus dalam fungsi:

```python
def create_model(num_classes=10):
    """
    Membuat model ResNet50 dengan bobot terbaru beserta transformasinya.
    """
    model_weights = torchvision.models.ResNet50_Weights.DEFAULT
    transforms = model_weights.transforms()
    model = torchvision.models.resnet50(weights=model_weights)

    # Sesuaikan output layer terakhir dengan jumlah kelas dataset
    model.fc = torch.nn.Linear(in_features=2048,
                               out_features=num_classes)
    return model, transforms

model, transforms = create_model()
print(transforms)
```

```text title="Output"
ImageClassification(
    crop_size=[224]
    resize_size=[232]
    mean=[0.485, 0.456, 0.406]
    std=[0.229, 0.224, 0.225]
    interpolation=InterpolationMode.BILINEAR
)
```

Penjelasannya:

- `fc` (*fully connected*) adalah layer terakhir ResNet50. Model lain bisa memakai nama berbeda, misalnya `classifier` atau `head`.
- Bobot aslinya dilatih di ImageNet dengan 1000 kelas. CIFAR10 hanya punya **10 kelas**, jadi layer terakhir diganti.
- `in_features=2048` tetap sama seperti aslinya.

## Ringkasan

- `create_model()` mengembalikan model dan transformasinya.
- ResNet50 punya sekitar 25,5 juta parameter.
