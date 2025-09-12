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
import samna  # Adicionado import do samna
import os  # Para mostrar diretório atual
try:
    from rich import print
except:
    pass

import sys
import matplotlib.pyplot as plt
from scipy import signal  # Adicionado para suavização
plt.rcParams['figure.figsize'] = [12, 4]
plt.rcParams['figure.dpi'] = 300

import warnings
warnings.filterwarnings('ignore')

from IPython import display

# Definição da rede - Ajustada para áudio
Nin = 16  # XyloAudio3 tem 16 canais de entrada do microfone
Nhidden = 32  # Aumentado para processar mais canais
Nout = 4  # Saídas para classificação
dt = 1e-3  # Aumentado para estabilidade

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
xylo_hdk_nodes, modules, versions = find_xylo_hdks()
print(versions)

hdk = None
for version, xylo in zip(versions, xylo_hdk_nodes):
    if version == "syns65302":
        hdk = xylo

if hdk is None:
    assert False, 'Este código requer uma XyloAudio 3 conectada.'

# Deploy na placa
if hdk:
    modSamna = xa3.XyloSamna(hdk, config, dt = dt) 

print(modSamna)

# Gera entrada Poisson
T = 100
f = 0.4
input_spikes = np.random.rand(T, Nin) < f
TSEvent.from_raster(input_spikes, dt, name = 'Poisson input events').plot();
plt.savefig('1_poisson_input_events.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico 1 salvo: Eventos Poisson de entrada")

# Executa na placa
out, _, r_d = modSamna(input_spikes, record = True)
del modSamna
print(r_d.keys())

plt.figure(figsize=(12, 6))
plt.imshow(r_d['Spikes'].T, aspect = 'auto', origin = 'lower')
plt.title('Hidden spikes - Hardware Real')
plt.ylabel('Channel')
plt.xlabel('Time steps')
plt.colorbar(label='Spikes')
plt.savefig('2_hidden_spikes_hardware.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico 2 salvo: Spikes ocultos (hardware)")

plt.figure(figsize=(12, 6))
TSContinuous(r_d['times'], r_d['Isyn'], name = 'Hidden synaptic currents').plot(stagger = 127)
plt.title('Hidden Synaptic Currents - Hardware Real')
plt.savefig('3_synaptic_currents_hardware.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico 3 salvo: Correntes sinápticas (hardware)")

plt.figure(figsize=(12, 6))
TSContinuous(r_d['times'], r_d['Vmem'], name = 'Hidden membrane potentials').plot(stagger = 127)
plt.title('Hidden Membrane Potentials - Hardware Real')
plt.savefig('4_membrane_potentials_hardware.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico 4 salvo: Potenciais de membrana (hardware)")

# Simulação bit-precisa
modSim = xa3.XyloSim.from_config(config, dt=dt)
print(modSim)
out, _, r_d = modSim(input_spikes, record = True)
del modSim
print(r_d.keys())

plt.figure(figsize=(12, 6))
plt.imshow(r_d['Spikes'].T, aspect = 'auto', origin = 'lower')
plt.title('Hidden spikes - Simulação Bit-Precisa')
plt.ylabel('Channel')
plt.xlabel('Time steps')
plt.colorbar(label='Spikes')
plt.savefig('5_hidden_spikes_simulation.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico 5 salvo: Spikes ocultos (simulação)")

plt.figure(figsize=(12, 6))
TSContinuous.from_clocked(r_d['Isyn'], dt, name = 'Hidden synaptic currents').plot(stagger = 127);
plt.title('Hidden Synaptic Currents - Simulação Bit-Precisa')
plt.savefig('6_synaptic_currents_simulation.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico 6 salvo: Correntes sinápticas (simulação)")

plt.figure(figsize=(12, 6))
TSContinuous.from_clocked(r_d['Vmem'], dt, name = 'Hidden membrane potentials').plot(stagger = 127);
plt.title('Hidden Membrane Potentials - Simulação Bit-Precisa')
plt.savefig('7_membrane_potentials_simulation.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico 7 salvo: Potenciais de membrana (simulação)")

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

# Configurar para usar microfone analógico como entrada
config.input_source = samna.xyloAudio3.InputSource.AnalogMicrophone

# VERIFICAÇÃO: Testar se a configuração é válida
is_valid_config, config_msg = samna.xyloAudio3.validate_configuration(config)
print(f"🔍 DEBUG: Configuração válida: {is_valid_config}")
if not is_valid_config:
    print(f"⚠️  Problema na configuração: {config_msg}")

# Verificar se o microfone está configurado corretamente
print(f"🔍 DEBUG: Fonte de entrada: {config.input_source}")
print(f"🔍 DEBUG: Modo de hibernação: {config.enable_hibernation_mode}")
print(f"🔍 DEBUG: Frontend digital ativo: {hasattr(config, 'digital_frontend')}")

output_mode = "Spike"  # Mudado para Spike para melhor visualização
hibernation = False
DN = True
T = 1000  # Duração de captura: 1000 steps × 1ms = 1 segundo (mais estável)

print("=== MODO MONITOR COM MICROFONE EM TEMPO REAL ===")
print("Configurando XyloMonitor para captura de áudio em tempo real...")
print(f"Tempo de captura: {T * dt * 1000:.0f}ms")

modMonitor = xa3.XyloMonitor(hdk, config, dt=dt, output_mode=output_mode, 
                            hibernation_mode=hibernation, dn_active=DN, 
                            power_frequency=50.)  # Frequência de medição de potência

print("Monitor configurado. Iniciando captura de áudio...")
print("🎤 FALE AGORA NO MICROFONE! (você tem 1 segundo)")

# CORREÇÃO: Input shape correto para o número de entradas da rede
# O XyloMonitor pega áudio do microfone automaticamente, mas precisa do shape correto
input_placeholder = np.zeros((T, Nin))  # Shape correto: (T, Nin) onde Nin = 16

# Captura áudio do microfone em tempo real
output, _, power_record = modMonitor(input_data=input_placeholder, record_power=True)

print(f"Áudio capturado! Shape da saída: {output.shape}")
print(f"Dados de potência capturados: {len(power_record) if power_record else 0} entradas")

# DEBUGGING: Verificar se houve atividade
total_spikes = output.sum() if output.size > 0 else 0
max_activity = output.max() if output.size > 0 else 0
print(f"🔍 DEBUG: Total de spikes: {total_spikes}")
print(f"🔍 DEBUG: Atividade máxima: {max_activity}")
print(f"🔍 DEBUG: Shape da saída: {output.shape}")

# Verificar configuração do microfone
print(f"🔍 DEBUG: Input source configurado: {config.input_source}")
print(f"🔍 DEBUG: Hibernation mode: {hibernation}")
print(f"🔍 DEBUG: DN ativo: {DN}")

if total_spikes == 0:
    print("⚠️  ATENÇÃO: Nenhuma atividade neural detectada!")
    print("   Possíveis causas:")
    print("   - Microfone não está funcionando")
    print("   - Volume muito baixo")
    print("   - Configuração incorreta do hardware")
    print("   - Rede neural não está processando corretamente")
else:
    print(f"✅ SUCESSO! Atividade neural detectada: {total_spikes} spikes")
    print(f"✅ Microfone está funcionando corretamente!")
    print(f"✅ Sistema capturou {output.shape[0]} timesteps de áudio")

# Visualizar resultados
if output.size > 0:
    plt.figure(figsize=(15, 8))
    
    plt.subplot(2, 2, 1)
    plt.plot(output.sum(axis=1))
    plt.title('Atividade Total dos Neurônios de Saída (Áudio Real)')
    plt.xlabel('Tempo (steps)')
    plt.ylabel('Spikes')
    plt.grid(True)
    
    plt.subplot(2, 2, 2)
    if output.shape[1] > 1:
        plt.imshow(output.T, aspect='auto', origin='lower', interpolation='nearest')
        plt.title('Padrão de Spikes dos Neurônios de Saída')
        plt.xlabel('Tempo (steps)')
        plt.ylabel('Neurônio')
        plt.colorbar(label='Spikes')
    
    # Mostrar consumo de energia se disponível
    if power_record and any(len(power_record.get(key, [])) > 0 for key in ['io_power', 'analog_power', 'digital_power']):
        plt.subplot(2, 2, 3)
        
        if 'io_power' in power_record and len(power_record['io_power']) > 0:
            plt.plot(power_record['io_power'] * 1e6, label='IO Power (µW)')
        if 'analog_power' in power_record and len(power_record['analog_power']) > 0:
            plt.plot(power_record['analog_power'] * 1e6, label='Analog Power (µW)')
        if 'digital_power' in power_record and len(power_record['digital_power']) > 0:
            plt.plot(power_record['digital_power'] * 1e6, label='Digital Power (µW)')
            
        plt.title('Consumo de Energia durante Processamento de Áudio')
        plt.xlabel('Amostra')
        plt.ylabel('Potência (µW)')
        plt.legend()
        plt.grid(True)
    
    plt.subplot(2, 2, 4)
    activity_over_time = output.sum(axis=1)
    if len(activity_over_time) > 10:
        # Suavizar para mostrar tendências
        from scipy import signal
        try:
            smoothed = signal.savgol_filter(activity_over_time, min(51, len(activity_over_time)//4*2+1), 3)
            plt.plot(smoothed)
            plt.title('Atividade Neural Suavizada (Resposta ao Áudio)')
        except:
            plt.plot(activity_over_time)
            plt.title('Atividade Neural (Resposta ao Áudio)')
    else:
        plt.plot(activity_over_time)
        plt.title('Atividade Neural (Resposta ao Áudio)')
    plt.xlabel('Tempo (steps)')
    plt.ylabel('Atividade')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('8_monitor_tempo_real_completo.png', dpi=300, bbox_inches='tight')
    print("✓ Gráfico 8 salvo: Análise completa do monitor em tempo real")
    plt.show()

del modMonitor

# Medição de consumo de energia com áudio real
print("\n=== MEDIÇÃO DETALHADA DE CONSUMO COM ÁUDIO REAL ===")
xylo_hdk_nodes, modules, versions = find_xylo_hdks()
print(xylo_hdk_nodes)

hdk = None
for version, xylo in zip(versions, xylo_hdk_nodes):
    if version == "syns65302":
        hdk = xylo

if hdk is None:
    assert False, 'Este código requer uma XyloAudio 3 conectada.'

# Configurar clock mais baixo para medição mais precisa
xa3utils.set_xylo_core_clock_freq(hdk, 6.25)

# Configurar para microfone
config.input_source = samna.xyloAudio3.InputSource.DigitalMicrophone

# Criar XyloSamna com medição de potência ativa
modSamna = xa3.XyloSamna(hdk, config, dt=10e-3, power_frequency=50.)
print(f"XyloSamna configurado: {modSamna}")

print("Iniciando medição de consumo com áudio real...")
print("Por favor, fale algo no microfone durante a medição...")

# Limpar buffer de potência antes da medição
modSamna._power_buf.clear_events()

# Simular entrada para trigger, mas o áudio vem do microfone
T = 500  # Tempo de medição: 500 steps × 10ms = 5 segundos
dummy_input = np.zeros((T, Nin))  # Input dummy, o áudio real vem do microfone

# Executar com medição de potência
out, _, record_dict = modSamna(dummy_input, record_power=True)
print(f"Saída processada: shape {out.shape}")
print(f"Dados de potência no record_dict: {list(record_dict.keys())}")

# Aguardar e coletar eventos de potência adicionais
from time import sleep
print("Aguardando dados de potência adicionais...")
sleep(3.)
additional_power = modSamna._power_buf.get_events()

# Processar dados de potência
power_data = {'io': [], 'analog': [], 'digital': []}
all_power_events = additional_power

if all_power_events:
    channels = samna.xyloAudio3.MeasurementChannels
    
    for p in all_power_events:
        if hasattr(p, 'channel') and hasattr(p, 'value'):
            if p.channel == int(channels.Io):
                power_data['io'].append(p.value)
            elif p.channel == int(channels.AnalogLogic):
                power_data['analog'].append(p.value)
            elif p.channel == int(channels.DigitalLogic):
                power_data['digital'].append(p.value)

# Calcular estatísticas de consumo
power_stats = {}
for channel, values in power_data.items():
    if values:
        power_stats[channel] = {
            'mean': np.mean(values) * 1e6,  # µW
            'std': np.std(values) * 1e6,    # µW
            'min': np.min(values) * 1e6,    # µW
            'max': np.max(values) * 1e6,    # µW
        }

# Exibir resultados
print("\n=== ESTATÍSTICAS DE CONSUMO DE ENERGIA ===")
for channel, stats in power_stats.items():
    print(f"{channel.upper()} Channel:")
    print(f"  Média: {stats['mean']:.1f} µW")
    print(f"  Desvio: {stats['std']:.1f} µW")
    print(f"  Mín: {stats['min']:.1f} µW")
    print(f"  Máx: {stats['max']:.1f} µW")
    print()

# Visualizar consumo e atividade neural
plt.figure(figsize=(15, 10))

# Gráfico 1: Atividade neural de saída
plt.subplot(2, 3, 1)
if out.size > 0:
    activity = out.sum(axis=1)
    plt.plot(activity)
    plt.title('Atividade Neural (Áudio Real)')
    plt.xlabel('Tempo')
    plt.ylabel('Spikes Total')
    plt.grid(True)

# Gráfico 2: Padrão de spikes
plt.subplot(2, 3, 2)
if out.size > 0 and out.shape[1] > 1:
    plt.imshow(out.T, aspect='auto', origin='lower', interpolation='nearest')
    plt.title('Padrão de Spikes por Neurônio')
    plt.xlabel('Tempo')
    plt.ylabel('Neurônio')
    plt.colorbar()

# Gráficos 3-5: Consumo de energia por canal
colors = ['blue', 'red', 'green']
for i, (channel, values) in enumerate(power_data.items()):
    plt.subplot(2, 3, 3 + i)
    if values:
        plt.plot(np.array(values) * 1e6, color=colors[i])
        plt.title(f'Consumo {channel.upper()} (µW)')
        plt.xlabel('Amostra')
        plt.ylabel('Potência (µW)')
        plt.grid(True)
        
        # Adicionar linha da média
        mean_val = np.mean(values) * 1e6
        plt.axhline(y=mean_val, color=colors[i], linestyle='--', alpha=0.7, 
                   label=f'Média: {mean_val:.1f} µW')
        plt.legend()

plt.subplot(2, 3, 6)
# Comparação total de consumo
if power_stats:
    channels_list = list(power_stats.keys())
    mean_powers = [power_stats[ch]['mean'] for ch in channels_list]
    
    plt.bar(channels_list, mean_powers, color=colors[:len(channels_list)])
    plt.title('Consumo Médio por Canal')
    plt.ylabel('Potência (µW)')
    plt.grid(True, axis='y')
    
    # Adicionar valores nos topos das barras
    for i, v in enumerate(mean_powers):
        plt.text(i, v + max(mean_powers) * 0.01, f'{v:.1f}', ha='center')

plt.tight_layout()

# Salvar figura completa com todos os subplots
plt.savefig('9_analise_completa_consumo_audio.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico 9 salvo: Figura completa da análise de consumo")

plt.show()

# Agora salvar gráficos individuais separadamente
print("\nSalvando gráficos individuais da análise de consumo...")

# Salvar atividade neural individualmente
if out.size > 0:
    plt.figure(figsize=(10, 6))
    activity = out.sum(axis=1)
    plt.plot(activity, linewidth=2)
    plt.title('Atividade Neural em Resposta ao Áudio Real', fontsize=14)
    plt.xlabel('Tempo (steps)', fontsize=12)
    plt.ylabel('Total de Spikes', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.savefig('10_atividade_neural_audio_real.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Gráfico 10 salvo: Atividade neural individual")

# Salvar padrão de spikes
if out.size > 0 and out.shape[1] > 1:
    plt.figure(figsize=(12, 6))
    im = plt.imshow(out.T, aspect='auto', origin='lower', interpolation='nearest', cmap='viridis')
    plt.title('Padrão de Spikes por Neurônio', fontsize=14)
    plt.xlabel('Tempo (steps)', fontsize=12)
    plt.ylabel('Neurônio', fontsize=12)
    plt.colorbar(im, label='Spikes')
    plt.savefig('11_padrao_spikes_audio_real.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Gráfico 11 salvo: Padrão de spikes individual")

# Salvar consumo por canal
counter = 12
for i, (channel, values) in enumerate(power_data.items()):
    if values:
        plt.figure(figsize=(10, 6))
        plt.plot(np.array(values) * 1e6, color=colors[i], linewidth=2)
        
        # Adicionar linha da média
        mean_val = np.mean(values) * 1e6
        plt.axhline(y=mean_val, color=colors[i], linestyle='--', alpha=0.7, 
                   label=f'Média: {mean_val:.1f} µW', linewidth=2)
        
        plt.title(f'Consumo de Energia - Canal {channel.upper()}', fontsize=14)
        plt.xlabel('Amostra de Medição', fontsize=12)
        plt.ylabel('Potência (µW)', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=11)
        plt.savefig(f'{counter}_consumo_{channel}_canal.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Gráfico {counter} salvo: Consumo do canal {channel}")
        counter += 1

# Salvar comparação entre canais
if power_stats:
    plt.figure(figsize=(10, 6))
    channels_list = list(power_stats.keys())
    mean_powers = [power_stats[ch]['mean'] for ch in channels_list]
    
    bars = plt.bar(channels_list, mean_powers, color=colors[:len(channels_list)], alpha=0.8)
    plt.title('Comparação de Consumo Médio por Canal', fontsize=14)
    plt.ylabel('Potência Média (µW)', fontsize=12)
    plt.grid(True, axis='y', alpha=0.3)
    
    # Adicionar valores nos topos das barras
    for i, (bar, v) in enumerate(zip(bars, mean_powers)):
        plt.text(bar.get_x() + bar.get_width()/2, v + max(mean_powers) * 0.01, 
                f'{v:.1f}', ha='center', va='bottom', fontweight='bold')
    
    plt.savefig(f'{counter}_comparacao_consumo_canais.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Gráfico {counter} salvo: Comparação entre canais")

print(f"\n📁 TODOS os gráficos foram salvos no diretório: {os.getcwd()}")
print(f"📊 Total de gráficos salvos: {counter} arquivos PNG")

# Resumo final
total_power = sum(power_stats[ch]['mean'] for ch in power_stats.keys())
print(f"\n=== RESUMO FINAL ===")
print(f"Consumo total médio: {total_power:.1f} µW")
print(f"Tempo de medição: ~{T * 10}ms")
print(f"Número de spikes processados: {out.sum() if out.size > 0 else 0}")

del modSamna

# Estimativa de clock
from rockpool.devices.xylo.syns65302 import cycles_model, est_clock_freq
print(f"Este modelo requer {cycles_model(config)} ciclos de clock por passo de tempo.")
print(f"Este modelo requer um clock mestre de {est_clock_freq(config, dt) / 1e6:.2f} MHz para operação em tempo real.")