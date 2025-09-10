import numpy as np
from scipy.io import wavfile

def wav_para_npy(caminho_wav, caminho_npy):
    taxa, dados = wavfile.read(caminho_wav)
    np.save(caminho_npy, dados)
    print(f'Arquivo convertido: {caminho_npy}')

if __name__ == "__main__":
    arquivos_wav = ["audio1.wav", "audio2.wav"]
    for caminho_wav in arquivos_wav:
        caminho_npy = caminho_wav.replace('.wav', '.npy')
        wav_para_npy(caminho_wav, caminho_npy)