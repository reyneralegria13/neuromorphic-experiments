import numpy as np
import matplotlib.pyplot as plt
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

# Nomes dos sons a serem testados
rare_sounds = ['glass', 'gun', 'scream', 'background']

# Loop para testar cada som e analisar a saída
for sound in rare_sounds:
    print(f'Testando som: {sound}')
    
    # Carrega o sample de áudio pré-gerado como spike train
    # ATENÇÃO: O arquivo .npy deve existir
    try:
        test_sample = np.load(f'afesim_sample/AFESimExternalSample_{sound}.npy', allow_pickle=True)
    except FileNotFoundError:
        print(f"Erro: Arquivo {f'afesim_sample/AFESimExternalSample_{sound}.npy'} não encontrado. Pule este som.")
        continue

    # Executa o modelo no modo accelerated time e registra os estados internos
    out, _, rec = Xmod(test_sample, record=True)
    
    # Realiza a predição e imprime o resultado
    prediction = rare_sounds[np.argmax(np.sum(out, axis=0))]
    print(f'Som detectado: {prediction} \n')

    # Visualiza os estados internos da rede (opcional)
    plt.figure(figsize=(15, 4))
    plt.subplot(131); plt.plot(rec['times'], rec['Vmem_out'], label=rare_sounds); plt.legend(); plt.grid(True); plt.xlabel('Time (s)'); plt.title('output Vmem');
    plt.subplot(132); plt.plot(rec['times'], out); plt.grid(True); plt.xlabel('Time (s)'); plt.title('output spikes');
    plt.subplot(133); plt.imshow(rec['Spikes'].T, aspect='auto', interpolation='none'); plt.xlabel('Timestep ($\\times$10ms)'); plt.ylabel('hidden neuron index'); plt.title('hidden neuron spikes');
    plt.show()