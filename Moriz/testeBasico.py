import samna
from rockpool.devices.xylo.syns65302 import xa3_devkit_utils as hdu

print("Testando comunicação com a placa...")
try:
    # Tenta instanciar a placa conectada
    board = samna.xyloAudio3.XyloAudio3TestBoard()
    print("Placa XyloAudio3 conectada:", board)
except Exception as e:
    print("Erro ao acessar a placa:", e)

print("Procurando placas XyloAudio 3...")
xylo_nodes = hdu.find_xylo_a3_boards()
print("Placas encontradas:", xylo_nodes)

xylo_board = xylo_nodes[0]
# Use xylo_board nas funções do seu pipeline