# Fungsi Multi Run

## Learning objectives

- Membuat tiga fungsi untuk eksperimen 3 dan 4.
- Memahami kenapa model cukup di-compile sekali.

## Tiga fungsi

| Fungsi | Untuk | Tugas |
| --- | --- | --- |
| `create_and_train_non_compiled_model()` | Eksperimen 3 | Buat model baru lalu latih. |
| `create_compiled_model()` | Eksperimen 4 | Buat model lalu compile. |
| `train_compiled_model()` | Eksperimen 4 | Latih model yang **sudah** di-compile. |

Kenapa eksperimen 4 dipisah jadi dua fungsi? Karena biaya optimasi compile besar di awal. Pada praktiknya kita **compile sekali**, lalu model itu dipakai berulang kali.

## Fungsi 1: tanpa compile

```python
def create_and_train_non_compiled_model(epochs=NUM_EPOCHS,
                                        learning_rate=LEARNING_RATE,
                                        disable_progress_bar=False):
    """
    Membuat dan melatih model tanpa compile.
    """
    model, _ = create_model()
    model.to(device)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=learning_rate)

    results = train(model=model,
                    train_dataloader=train_dataloader,
                    test_dataloader=test_dataloader,
                    loss_fn=loss_fn,
                    optimizer=optimizer,
                    epochs=epochs,
                    device=device,
                    disable_progress_bar=disable_progress_bar)
    return results
```

`model, _` berarti transformasi yang dikembalikan diabaikan, karena data sudah diolah.

## Fungsi 2: compile

```python
def create_compiled_model():
    """
    Membuat model lalu meng-compile-nya.
    """
    model, _ = create_model()
    model.to(device)

    compile_start_time = time.time()
    ### Baru di PyTorch 2.x ###
    compiled_model = torch.compile(model)
    ###########################
    compile_end_time = time.time()

    compile_time = compile_end_time - compile_start_time

    print(f"Time to compile: {compile_time} | Note: The first time you compile your model, the first few epochs will be slower than subsequent runs.")
    return compiled_model
```

## Fungsi 3: latih compiled model

```python
def train_compiled_model(model,
                         epochs=NUM_EPOCHS,
                         learning_rate=LEARNING_RATE,
                         disable_progress_bar=False):
    """
    Melatih model yang sudah di-compile.
    """
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=learning_rate)

    compile_results = train(model=model,
                            train_dataloader=train_dataloader,
                            test_dataloader=test_dataloader,
                            loss_fn=loss_fn,
                            optimizer=optimizer,
                            epochs=epochs,
                            device=device,
                            disable_progress_bar=disable_progress_bar)

    return compile_results
```

Di fungsi ini tidak ada `torch.compile()`. Model datang dari luar, sudah siap pakai.

## Ringkasan

- Compile sekali di awal, lalu latih berkali-kali.
