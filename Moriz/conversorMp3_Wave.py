from pydub import AudioSegment
import os

def mp3_para_wav(caminho_mp3, caminho_wav):
    audio = AudioSegment.from_mp3(caminho_mp3)
    audio.export(caminho_wav, format="wav")
    print(f'Arquivo convertido: {caminho_wav}')

if __name__ == "__main__":
    arquivos_mp3 = ["audio1.mp3", "audio2.mp3"]
    for caminho_mp3 in arquivos_mp3:
        caminho_wav = os.path.splitext(caminho_mp3)[0] + ".wav"
        mp3_para_wav(caminho_mp3, caminho_wav)