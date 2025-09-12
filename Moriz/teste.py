import samna
deviceInfo = samna.device.get_unopened_devices()
for info in deviceInfo:
    print(info)