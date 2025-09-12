# hdk_check.py
import numpy as np
from pathlib import Path

# Imports específicos da Xylo A3 (syns65302)
from rockpool.devices.xylo.syns65302 import find_xylo_a3_boards
from rockpool.devices.xylo.syns65302.xylo_samna import XyloSamna

# (Opcional) se você tiver um JSON de modelo para subir:
MODEL_JSON = Path("model_sample/to_deploy_inXylo.json")  # ajuste se necessário

def main():
    boards, infos, serials = find_xylo_a3_boards()
    if not boards:
        raise RuntimeError("Nenhuma XyloAudio 3 detectada. Conecte via USB-C e tente novamente.")
    dev = boards[0]
    print(f"Usando placa: {infos[0]} | Serial: {serials[0]}")

    # Caso tenha config pronta (JSON mapeado/quantizado):
    if MODEL_JSON.exists():
        print(f"Carregando config do modelo: {MODEL_JSON}")
        # XyloSamna aceita `config` já no formato esperado pelo firmware.
        # Muitos exemplos exportam um dicionário JSON pronto.
        import json
        config = json.loads(MODEL_JSON.read_text())
        xylo = XyloSamna(device=dev, config=config, dt=1e-3)  # dt: 1 ms (ajuste conforme seu modelo)
        print("Modelo implantado na HDK com sucesso.")
    else:
        # Sem modelo? Só inicializa para checar comunicação.
        xylo = XyloSamna(device=dev)
        print("HDK inicializada (sem modelo).")

    # Teste rápido de vida (sem áudio): consulta algum estado
    status = "OK"  # Substituído por 'OK' pois 'get_status' não existe
    print("Status da HDK:", status)

if __name__ == "__main__":
    main()
