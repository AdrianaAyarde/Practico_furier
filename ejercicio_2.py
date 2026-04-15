import numpy as np
import matplotlib.pyplot as plt
import wave

# =========================
# 1. Cargar audio WAV
# =========================
archivo = "audio.wav"

with wave.open(archivo, 'rb') as wav:
    fs = wav.getframerate()        # frecuencia de muestreo
    n_muestras = wav.getnframes()  # número de muestras
    n_canales = wav.getnchannels() # mono o estéreo
    datos = wav.readframes(n_muestras)

audio = np.frombuffer(datos, dtype=np.int16)

# Si es estéreo, tomar solo un canal
if n_canales == 2:
    audio = audio[::2]

# Pasar a float y normalizar
audio = audio.astype(np.float32)
audio = audio / np.max(np.abs(audio))

# =========================
# 2. Añadir ruido
# =========================
nivel_ruido = 0.20   # cambia este valor: 0.05, 0.1, 0.2, 0.4...
ruido = nivel_ruido * np.random.randn(len(audio))
audio_ruidoso = audio + ruido

# Limitar entre -1 y 1
audio_ruidoso = np.clip(audio_ruidoso, -1, 1)

# =========================
# 3. Eje de tiempo
# =========================
t = np.linspace(0, len(audio)/fs, len(audio), endpoint=False)

# =========================
# 4. FFT señal original
# =========================
N = len(audio)
X_fft = np.fft.fft(audio)
frecuencias = np.fft.fftfreq(N, d=1/fs)

n_mitad = N // 2
f_positivas = frecuencias[:n_mitad]
magnitud = np.abs(X_fft[:n_mitad]) * 2 / N

# =========================
# 5. FFT señal con ruido
# =========================
X_fft_ruido = np.fft.fft(audio_ruidoso)
magnitud_ruido = np.abs(X_fft_ruido[:n_mitad]) * 2 / N

# =========================
# 6. Frecuencia dominante
# =========================
indice_max_original = np.argmax(magnitud[1:]) + 1
frecuencia_dom_original = f_positivas[indice_max_original]

indice_max_ruido = np.argmax(magnitud_ruido[1:]) + 1
frecuencia_dom_ruido = f_positivas[indice_max_ruido]

print("Frecuencia dominante original:", round(frecuencia_dom_original, 2), "Hz")
print("Frecuencia dominante con ruido:", round(frecuencia_dom_ruido, 2), "Hz")

# =========================
# 7. Guardar audio con ruido
# =========================
audio_guardar = (audio_ruidoso * 32767).astype(np.int16)

with wave.open("audio_con_ruido.wav", "wb") as wav_out:
    wav_out.setnchannels(1)
    wav_out.setsampwidth(2)   # 16 bits
    wav_out.setframerate(fs)
    wav_out.writeframes(audio_guardar.tobytes())

print("Se guardó el archivo: audio_con_ruido.wav")

# =========================
# 8. Gráficas
# =========================
plt.figure(figsize=(12, 10))

plt.subplot(2, 2, 1)
plt.plot(t, audio, color='blue')
plt.title("Señal original en el tiempo")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)

plt.subplot(2, 2, 2)
plt.plot(t, audio_ruidoso, color='red')
plt.title("Señal con ruido en el tiempo")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)

plt.subplot(2, 2, 3)
plt.plot(f_positivas, magnitud, color='green')
plt.title("Espectro FFT original")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Amplitud")
plt.xlim(0, min(2000, fs/2))
plt.grid(True)

plt.subplot(2, 2, 4)
plt.plot(f_positivas, magnitud_ruido, color='orange')
plt.title("Espectro FFT con ruido")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Amplitud")
plt.xlim(0, min(2000, fs/2))
plt.grid(True)

plt.tight_layout()
plt.show()