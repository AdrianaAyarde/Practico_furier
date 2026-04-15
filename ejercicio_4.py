import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# =========================
# 1. Cargar imagen
# =========================
archivo = "imagen.jfif"

img = Image.open(archivo).convert("L")   # convertir a escala de grises
imagen = np.array(img, dtype=np.float32)

# =========================
# 2. FFT2 de la imagen
# =========================
F = np.fft.fft2(imagen)
F_shift = np.fft.fftshift(F)   # centra las bajas frecuencias

# Espectro de amplitud
espectro = np.log(1 + np.abs(F_shift))

# =========================
# 3. Crear filtro pasa-bajo
# =========================
filas, columnas = imagen.shape
centro_fila, centro_col = filas // 2, columnas // 2

radio = 50   # puedes probar 20, 40, 60, 80...

mascara = np.zeros((filas, columnas), dtype=np.uint8)

for i in range(filas):
    for j in range(columnas):
        distancia = np.sqrt((i - centro_fila)**2 + (j - centro_col)**2)
        if distancia <= radio:
            mascara[i, j] = 1

# Aplicar máscara
F_filtrada = F_shift * mascara

# Espectro filtrado
espectro_filtrado = np.log(1 + np.abs(F_filtrada))

# =========================
# 4. Transformada inversa
# =========================
F_ishift = np.fft.ifftshift(F_filtrada)
imagen_filtrada = np.fft.ifft2(F_ishift)
imagen_filtrada = np.abs(imagen_filtrada)

# =========================
# 5. Guardar imagen filtrada
# =========================
imagen_guardar = np.clip(imagen_filtrada, 0, 255).astype(np.uint8)
Image.fromarray(imagen_guardar).save("imagen_filtrada.png")

print("Se guardó la imagen filtrada como: imagen_filtrada.png")

# =========================
# 6. Mostrar resultados
# =========================
plt.figure(figsize=(12, 10))

plt.subplot(2, 2, 1)
plt.imshow(imagen, cmap="gray")
plt.title("Imagen original")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(espectro, cmap="gray")
plt.title("Espectro de amplitud")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(mascara, cmap="gray")
plt.title("Máscara pasa-bajo")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(imagen_filtrada, cmap="gray")
plt.title("Imagen filtrada")
plt.axis("off")

plt.tight_layout()
plt.show()