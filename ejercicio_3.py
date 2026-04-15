import numpy as np
import matplotlib.pyplot as plt
import wave

# =========================
# 1. Cargar audio WAV
# =========================
archivo = "audio.wav"

with wave.open(archivo, 'rb') as wav:
    fs = wav.getframerate()         # frecuencia de muestreo
    n_muestras = wav.getnframes()   # número de muestras
    n_canales = wav.getnchannels()  # mono o estéreo
    datos = wav.readframes(n_muestras)

audio = np.frombuffer(datos, dtype=np.int16)

# Si es estéreo, tomar solo un canal
if n_canales == 2:
    audio = audio[::2]

# Convertir a float y normalizar
audio = audio.astype(np.float32)
audio = audio / np.max(np.abs(audio))

# =========================
# 2. Eje de tiempo
# =========================
t = np.linspace(0, len(audio)/fs, len(audio), endpoint=False)

# =========================
# 3. FFT de la señal
# =========================
N = len(audio)
X_fft = np.fft.fft(audio)
frecuencias = np.fft.fftfreq(N, d=1/fs)

# =========================
# 4. Filtro pasa-bajo
# =========================
fc = 1000  # frecuencia de corte en Hz, puedes cambiarla

# Crear máscara: deja pasar solo las frecuencias menores a fc
mascara = np.abs(frecuencias) <= fc

# Aplicar filtro en frecuencia
X_fft_filtrada = X_fft * mascara

# =========================
# 5. Reconstruir señal filtrada
# =========================
audio_filtrado = np.fft.ifft(X_fft_filtrada).real

# Normalizar por seguridad
audio_filtrado = audio_filtrado / np.max(np.abs(audio_filtrado))

# =========================
# 6. Espectros para graficar
# =========================
n_mitad = N // 2
f_positivas = frecuencias[:n_mitad]
magnitud_original = np.abs(X_fft[:n_mitad]) * 2 / N
magnitud_filtrada = np.abs(X_fft_filtrada[:n_mitad]) * 2 / N

# =========================
# 7. Frecuencia dominante
# =========================
indice_max_original = np.argmax(magnitud_original[1:]) + 1
frecuencia_dom_original = f_positivas[indice_max_original]

indice_max_filtrada = np.argmax(magnitud_filtrada[1:]) + 1
frecuencia_dom_filtrada = f_positivas[indice_max_filtrada]

print("Frecuencia dominante original:", round(frecuencia_dom_original, 2), "Hz")
print("Frecuencia dominante filtrada:", round(frecuencia_dom_filtrada, 2), "Hz")

# =========================
# 8. Guardar audio filtrado
# =========================
audio_guardar = (audio_filtrado * 32767).astype(np.int16)

with wave.open("audio_filtrado.wav", "wb") as wav_out:
    wav_out.setnchannels(1)
    wav_out.setsampwidth(2)   # 16 bits
    wav_out.setframerate(fs)
    wav_out.writeframes(audio_guardar.tobytes())

print("Se guardó el archivo: audio_filtrado.wav")

# =========================
# 9. Gráficas
# =========================
plt.figure(figsize=(12, 10))

plt.subplot(2, 2, 1)
plt.plot(t, audio, color='blue')
plt.title("Señal original en el tiempo")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)

plt.subplot(2, 2, 2)
plt.plot(t, audio_filtrado, color='red')
plt.title("Señal filtrada en el tiempo")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)

plt.subplot(2, 2, 3)
plt.plot(f_positivas, magnitud_original, color='green')
plt.title("Espectro FFT original")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Amplitud")
plt.xlim(0, min(3000, fs/2))
plt.grid(True)

plt.subplot(2, 2, 4)
plt.plot(f_positivas, magnitud_filtrada, color='orange')
plt.title("Espectro FFT filtrado")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Amplitud")
plt.xlim(0, min(3000, fs/2))
plt.grid(True)

plt.tight_layout()
plt.show()