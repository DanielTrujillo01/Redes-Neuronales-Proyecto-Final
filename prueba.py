import torch

print("PyTorch:", torch.__version__)
print("CUDA del paquete:", torch.version.cuda)
print("GPU disponible:", torch.cuda.is_available())


if torch.cuda.is_available():
    device = torch.device("cuda:0")

    # Crear matrices directamente en la GPU
    a = torch.randn(2000, 2000, device=device)
    b = torch.randn(2000, 2000, device=device)

    # Multiplicación de matrices
    c = a @ b

    # Esperar a que la GPU termine
    torch.cuda.synchronize()

    print("Dispositivo del resultado:", c.device)
    print("Forma del resultado:", c.shape)
    print("Operación en GPU completada correctamente.")
