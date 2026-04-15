import numpy as np
import matplotlib.pyplot as plt
import wave

archivo = "audio.wav"

with wave.open(archivo, 'rb') as wav:
    fs = wav.getframerate()      # frecuencia de muestreo
    n_muestras = wav.getnframes()  # número de muestras
    n_canales = wav.getnchannels() # mono o estéreo
    datos = wav.readframes(n_muestras)

# Convertir audio a arreglo numpy
audio = np.frombuffer(datos, dtype=np.int16)

# Si es estéreo, tomar solo un canal
if n_canales == 2:
    audio = audio[::2]


# 2. Eje de tiempo

t = np.linspace(0, len(audio)/fs, len(audio), endpoint=False)


# 3. FFT

N = len(audio)
X_fft = np.fft.fft(audio)
frecuencias = np.fft.fftfreq(N, d=1/fs)

# Solo mitad positiva

n_mitad = N // 2
f_positivas = frecuencias[:n_mitad]
magnitud = np.abs(X_fft[:n_mitad]) * 2 / N

# 4. Frecuencia dominante
indice_max = np.argmax(magnitud[1:]) + 1   # ignora 0 Hz
frecuencia_dominante = f_positivas[indice_max]

print("Frecuencia de muestreo:", fs, "Hz")
print("Número de muestras:", N)
print("Frecuencia dominante:", round(frecuencia_dominante, 2), "Hz")


# 5. Gráficas

plt.figure(figsize=(10, 8))

plt.subplot(2,1,1)
plt.plot(t, audio, color='blue')
plt.title("Señal de audio en el tiempo")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)

plt.subplot(2,1,2)
plt.plot(f_positivas, magnitud, color='green')
plt.title("Espectro de Frecuencias (FFT)")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Amplitud")
plt.xlim(0, min(2000, fs/2))   # mostrar parte útil del espectro
plt.grid(True)

plt.tight_layout()
plt.show()