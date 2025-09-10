# Escolha da placa
xylo_board_name = 'XyloAudio3'

# Imports
from IPython.display import Image
Image('xylo-a3-block-level.png')
Image('XyloSamna.png', width=400)

from rockpool.nn.modules import LIFTorch, LinearTorch
from rockpool.nn.combinators import Sequential, Residual
from rockpool.transform import quantize_methods as q
from rockpool import TSEvent, TSContinuous

import rockpool.devices.xylo.syns65302 as xa3
from rockpool.devices.xylo.syns65302 import xa3_devkit_utils as xa3utils

import numpy as np
try:
    from rich import print
except:
    pass

import sys
import matplotlib.pyplot as plt
plt.rcParams['figure.figsize'] = [12, 4]
plt.rcParams['figure.dpi'] = 300

import warnings
warnings.filterwarnings('ignore')

from IPython import display

# Definição da rede
Nin = 2
Nhidden = 4
Nout = 2
dt = 1e-3

net = Sequential(
    LinearTorch((Nin, Nhidden), has_bias = False),
    LIFTorch(Nhidden, dt = dt),
    Residual(
        LinearTorch((Nhidden, Nhidden), has_bias = False),
        LIFTorch(Nhidden, has_rec = True, threshold = 1., dt = dt),
    ),
    LinearTorch((Nhidden, Nout), has_bias = False),
    LIFTorch(Nout, dt = dt),
)
print(net)

# Mapeamento para hardware
spec = xa3.mapper(net.as_graph(),  weight_dtype='float', threshold_dtype='float', dash_dtype='float')
spec.update(q.global_quantize(**spec))

config, is_valid, msg = xa3.config_from_specification(**spec)
if not is_valid:
    print(msg)

# Conexão com a placa
from rockpool.devices.xylo import find_xylo_hdks

# Busca placas conectadas
xylo_hdk_nodes, modules, versions = find_xylo_hdks()

print("Versões encontradas:", versions)
print("Placas encontradas:", xylo_hdk_nodes)

# Seleciona a XyloAudio 3
hdk = None
for version, xylo in zip(versions, xylo_hdk_nodes):
    if version == "syns65302":
        hdk = xylo

if hdk is None:
    print("Nenhuma XyloAudio 3 conectada.")
else:
    print("Placa conectada:", hdk)

# Deploy na placa
if hdk:
    modSamna = xa3.XyloSamna(hdk, config, dt = dt) 

print(modSamna)

# Gera entrada Poisson
T = 100
f = 0.4
input_spikes = np.random.rand(T, Nin) < f
TSEvent.from_raster(input_spikes, dt, name = 'Poisson input events').plot();

# Executa na placa
out, _, r_d = modSamna(input_spikes, record = True)
del modSamna
print(r_d.keys())

plt.figure()
plt.imshow(r_d['Spikes'].T, aspect = 'auto', origin = 'lower')
plt.title('Hidden spikes')
plt.ylabel('Channel')

plt.figure()
TSContinuous(r_d['times'], r_d['Isyn'], name = 'Hidden synaptic currents').plot(stagger = 127)

plt.figure()
TSContinuous(r_d['times'], r_d['Vmem'], name = 'Hidden membrane potentials').plot(stagger = 127)

# Simulação bit-precisa
modSim = xa3.XyloSim.from_config(config, dt=dt)
print(modSim)
out, _, r_d = modSim(input_spikes, record = True)
del modSim
print(r_d.keys())

plt.figure()
plt.imshow(r_d['Spikes'].T, aspect = 'auto', origin = 'lower')
plt.title('Hidden spikes')
plt.ylabel('Channel')

plt.figure()
TSContinuous.from_clocked(r_d['Isyn'], dt, name = 'Hidden synaptic currents').plot(stagger = 127);

plt.figure()
TSContinuous.from_clocked(r_d['Vmem'], dt, name = 'Hidden membrane potentials').plot(stagger = 127);

# Deploy em modo monitor (microfone como entrada)
from rockpool.devices.xylo import find_xylo_hdks
xylo_hdk_nodes, modules, versions = find_xylo_hdks()
print(xylo_hdk_nodes)

hdk = None
for version, xylo in zip(versions, xylo_hdk_nodes):
    if version == "syns65302":
        hdk = xylo

if hdk is None:
    assert False, 'Este código requer uma XyloAudio 3 conectada.'

output_mode = "Vmem"
hibernation = False
DN = True
T = 100

modMonitor = xa3.XyloMonitor(hdk, config, dt = dt, output_mode=output_mode, hibernation_mode=hibernation, dn_active=DN)
output, _, _ = modMonitor(input_data=np.zeros((T, Nin)))
del modMonitor

# Medição de consumo de energia
xylo_hdk_nodes, modules, versions = find_xylo_hdks()
print(xylo_hdk_nodes)

hdk = None
for version, xylo in zip(versions, xylo_hdk_nodes):
    if version == "syns65302":
        hdk = xylo

if hdk is None:
    assert False, 'Este código requer uma XyloAudio 3 conectada.'

import samna
xa3utils.set_xylo_core_clock_freq(hdk, 6.25)
modSamna = xa3.XyloSamna(hdk, config, dt = 10e-3, power_frequency=20.)
print(modSamna)

T = 1000
f = 0.4
input_spikes = np.random.rand(T, Nin) < f
out, _, record_dict = modSamna(input_spikes, record_power = True)
print(record_dict)

from time import sleep
modSamna._power_buf.get_events()
sleep(5.)
power = modSamna._power_buf.get_events()

power_idle = ([], [], [])
for p in power:
    power_idle[p.channel].append(p.value)

channels = samna.xyloAudio3.MeasurementChannels

# Calcula a média apenas para canais com dados
idle_power_per_channel = []
for channel_data in power_idle:
    if len(channel_data) > 0:
        idle_power_per_channel.append(np.mean(channel_data))
    else:
        idle_power_per_channel.append(0.0)

io_power = idle_power_per_channel[channels.Io] 
analog_power = idle_power_per_channel[channels.AnalogLogic] 
digital_power = idle_power_per_channel[channels.DigitalLogic]
print(f'XyloAudio 3\nAll IO:\t\t{io_power * 1e6:.1f} µW\nAFE core:\t{analog_power * 1e6:.1f} µW\nSNN core logic:\t{digital_power*1e6:.1f} µW')

del modSamna

# Estimativa de clock
from rockpool.devices.xylo.syns65302 import cycles_model, est_clock_freq
print(f"Este modelo requer {cycles_model(config)} ciclos de clock por passo de tempo.")
print(f"Este modelo requer um clock mestre de {est_clock_freq(config, dt) / 1e6:.2f} MHz para operação em tempo real.")

if hdk is not None:
    # Exemplo de configuração mínima
    config = None  # Substitua por sua configuração real
    dt = 1e-3
    # modSamna = xa3.XyloSamna(hdk, config, dt=dt)  # Descomente se tiver config
    # print("Objeto XyloSamna:", modSamna)