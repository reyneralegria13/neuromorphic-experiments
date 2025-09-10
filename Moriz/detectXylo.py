# 1. A importação correta
from rockpool.devices.xylo import find_xylo_hdks

# 2. A chamada da função para encontrar a placa
print("Procurando HDKs conectadas...")
connected_hdks, support_modules, chip_versions = find_xylo_hdks()

if not connected_hdks:
    raise SystemExit("[!] Nenhuma HDK detectada.")

# 3. Atribuição do objeto da placa
xylo = connected_hdks[0]
print("\n[OK] Placa inicializada:", xylo)