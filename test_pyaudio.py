import pyaudio
import wave
import sys

def play_wav(filename):
    print(f"📖 Opening {filename}...")
    try:
        wf = wave.open(filename, 'rb')
    except FileNotFoundError:
        print(f"❌ Error: {filename} not found.")
        return

    p = pyaudio.PyAudio()

    # Get device info for index 2
    try:
        dev_info = p.get_device_info_by_index(2)
        print(f"🎯 Targeting device 2: {dev_info['name']}")
    except Exception as e:
        print(f"⚠️ Could not get info for device 2: {e}")
        dev_info = p.get_default_output_device_info()
        print(f"🏠 Using default device: {dev_info['name']}")

    stream = p.open(format=p.get_format_from_width(wf.getsampwidth()),
                    channels=wf.getnchannels(),
                    rate=wf.getframerate(),
                    output=True,
                    output_device_index=dev_info['index'])

    print(f"🔊 Playing at {wf.getframerate()}Hz, {wf.getnchannels()} channels...")
    data = wf.readframes(1024)

    while len(data) > 0:
        stream.write(data)
        data = wf.readframes(1024)

    print("✅ Done.")
    stream.stop_stream()
    stream.close()
    p.terminate()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        play_wav(sys.argv[1])
    else:
        play_wav("test_output.wav")
