import pyaudio
import numpy as np
import time

def test_mic():
    CHUNK = 1024
    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = 16000

    p = pyaudio.PyAudio()

    print("Available Audio Input Devices:")
    info = p.get_host_api_info_by_index(0)
    numdevices = info.get('deviceCount')
    default_input_device = p.get_default_input_device_info()
    print(f"Default Input Device: {default_input_device['index']} - {default_input_device['name']}")
    
    for i in range(0, numdevices):
        if (p.get_device_info_by_host_api_device_index(0, i).get('maxInputChannels')) > 0:
            print("Input Device id ", i, " - ", p.get_device_info_by_host_api_device_index(0, i).get('name'))

    print("\nOpening stream on default device...")
    try:
        stream = p.open(format=FORMAT,
                        channels=CHANNELS,
                        rate=RATE,
                        input=True,
                        frames_per_buffer=CHUNK)
    except Exception as e:
        print(f"Failed to open stream: {e}")
        return

    print("Recording... (Press Ctrl+C to stop)")
    print("Please speak into the microphone.")
    
    try:
        while True:
            data = stream.read(CHUNK, exception_on_overflow=False)
            audio_data = np.frombuffer(data, dtype=np.int16)
            volume = np.abs(audio_data).mean()
            # Visual bar
            bars = "#" * int(volume / 50)
            print(f"Volume: {volume:.2f} {bars}")
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()

if __name__ == "__main__":
    test_mic()
