# hdk_check.py
from rockpool.devices.xylo import find_xylo_hdks

def main():
    hdks, mods, chips = find_xylo_hdks()
    print("HDKs:", hdks)
    print("Suporte:", [m.__name__ for m in mods])
    print("Chip versions:", chips)

    if not hdks:
        print("[!] Nenhuma HDK encontrada.")
        return

    hdk = hdks[0]
    mod = mods[0]
    xs = mod.XyloSamna(hdk)
    print("Device:", getattr(xs, "device_name", type(hdk).__name__))
    print("[OK] Link HDK ↔ Rockpool funcional.")

if __name__ == "__main__":
    main()
