import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from rockpool.devices.xylo.syns65302 import xa3_devkit_utils as hdu
from rockpool.devices.xylo.syns65302 import XyloSamna
from rockpool.nn.networks import SynNet
from rockpool.nn.modules import LIFTorch
from rockpool.devices.xylo.syns65302 import config_from_specification, mapper
import warnings
import samna

warnings.filterwarnings("ignore")

# Detecta a placa conectada
xylo_nodes = hdu.find_xylo_a3_boards()
if not xylo_nodes:
    raise RuntimeError("Nenhuma placa XyloAudio 3 encontrada.")
xylo_board = xylo_nodes[0]

# Define os parâmetros do modelo e carrega o checkpoint treinado
# O modelo de exemplo foi treinado para detectar sons como 'glass', 'gun', 'scream' e 'background'.
# ATENÇÃO: O arquivo do modelo 'to_deploy_inXylo.json' e os arquivos .npy de áudio devem existir
# nos respectivos diretórios 'model_sample' e 'afesim_sample' para que este script funcione.
ckpt = 'model_sample/to_deploy_inXylo.json'
arch_params = {'n_classes': 4,
               'n_channels': 16,
               'size_hidden_layers': [63, 63, 63],
               'time_constants_per_layer': [3, 7, 7],
               'tau_syn_base': 0.02,
               'tau_mem': 0.02,
               'tau_syn_out': 0.02,
               'neuron_model': LIFTorch,
               'dt': 0.00994,
               'output': 'vmem'}
model_dt = 0.009994

# Define e carrega o modelo
model = SynNet(**arch_params)
model.load(ckpt)

# Mapeia, quantiza e constrói o objeto de configuração para a placa XyloAudio 3
spec = mapper(model.as_graph(), weight_dtype='float', threshold_dtype='float', dash_dtype='float')
xylo_conf, is_valid, msg = config_from_specification(**spec)

# Encontra a placa XyloAudio 3 conectada
print("Procurando placas XyloAudio 3...")
xylo_nodes = hdu.find_xylo_a3_boards()
if len(xylo_nodes) == 0:
    raise ValueError('Nenhuma placa de desenvolvimento XyloAudio 3 conectada foi encontrada.')
xa3 = xylo_nodes[0]
print("Placa encontrada!")

# Instancia o XyloSamna e implanta o modelo na placa
Xmod = XyloSamna(device=xa3, config=xylo_conf, dt=model_dt)
print("[OK] Placa inicializada com o modelo.")

# Nomes dos arquivos de áudio a serem testados
audio_files = ['audio1.wav', 'audio2.wav']

def audio_to_spiketrain(audio_path, n_channels=16):
    # Carrega o áudio
    sr, data = wavfile.read(audio_path)
    # Normaliza e converte para float
    data = data.astype(np.float32) / np.max(np.abs(data))
    # Redimensiona para n_channels (simples: repete ou corta)
    if data.ndim == 1:
        data = np.tile(data, (n_channels, 1))
    elif data.shape[1] != n_channels:
        data = data[:, :n_channels].T
    else:
        data = data.T
    # Threshold simples para gerar spikes
    spikes = (data > 0.5).astype(np.float32)
    return spikes  # Agora shape: (n_channels, T)

# Loop para testar cada áudio e analisar a saída
for audio_path in audio_files:
    print(f'Testando arquivo: {audio_path}')
    try:
        test_sample = audio_to_spiketrain(audio_path, n_channels=arch_params['n_channels'])
    except FileNotFoundError:
        print(f"Erro: Arquivo {audio_path} não encontrado. Pule este áudio.")
        continue

    out, _, rec = Xmod(test_sample, record=True)
    prediction = np.argmax(np.sum(out, axis=0))
    print(f'Classe detectada: {prediction} \n')

    plt.figure(figsize=(15, 4))
    plt.subplot(131); plt.plot(rec['times'], rec['Vmem_out'], label=audio_path); plt.legend(); plt.grid(True); plt.xlabel('Time (s)'); plt.title('output Vmem');
    plt.subplot(132); plt.plot(rec['times'], out); plt.grid(True); plt.xlabel('Time (s)'); plt.title('output spikes');
    plt.subplot(133); plt.imshow(rec['Spikes'].T, aspect='auto', interpolation='none'); plt.xlabel('Timestep ($\\times$10ms)'); plt.ylabel('hidden neuron index'); plt.title('hidden neuron spikes');
    plt.show()