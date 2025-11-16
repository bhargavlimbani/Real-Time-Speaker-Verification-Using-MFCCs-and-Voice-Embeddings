!pip install -q speechbrain pydub librosa ipywidgets matplotlib numpy soundfile

import base64, io, torch, librosa, numpy as np
import soundfile as sf
from pydub import AudioSegment
import matplotlib.pyplot as plt
from IPython.display import Javascript, display, Audio
import ipywidgets as widgets
from speechbrain.pretrained import EncoderClassifier
from google.colab import output as gcolab_output


SAMPLE_RATE = 16000
RECORD_SECONDS = 4

print("⏳ Loading ECAPA model...")
model = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="ecapa_model"
)
print("✅ Model Loaded\n")

js_code = f"""
function recordAudio(name) {{
  navigator.mediaDevices.getUserMedia({{audio:true}}).then(stream=>{{
    const rec = new MediaRecorder(stream);
    let data = [];
    rec.ondataavailable = e => data.push(e.data);
    rec.start();

    setTimeout(()=>rec.stop(), {RECORD_SECONDS*1000});

    rec.onstop = () => {{
      const blob = new Blob(data, {{type:'audio/webm'}});
      var reader = new FileReader();
      reader.onloadend = () => {{
        var base64 = reader.result.split(',')[1];
        google.colab.kernel.invokeFunction(
          'save_audio',
          [base64, name],
          {{}}
        );
      }};
      reader.readAsDataURL(blob);
      stream.getTracks().forEach(t => t.stop());
    }};
  }});
}}
"""
display(Javascript(js_code))

out = widgets.Output()
p1 = widgets.Output()
p2 = widgets.Output()
cmp = widgets.Output()

display(out, p1, p2, cmp)

def save_audio(b64, name):
    audio_bytes = base64.b64decode(b64)
    audio = AudioSegment.from_file(io.BytesIO(audio_bytes), format="webm")
    audio = audio.set_frame_rate(SAMPLE_RATE).set_channels(1)
    filename = f"{name}.wav"
    audio.export(filename, format="wav")

    with out:
        print(f"✔ Saved {filename}")

    if name == "sample1":
        plot_full_diagrams(filename, "Enrollment", p1)
    elif name == "sample2":
        plot_full_diagrams(filename, "Verification", p2)

gcolab_output.register_callback("save_audio", save_audio)

def plot_full_diagrams(path, title_name, box):
    y, sr = librosa.load(path, sr=SAMPLE_RATE)
    duration = len(y) / sr

    # Compute MFCC, Spectrogram
    n_fft = 4096
    hop_length = 512
    n_mfcc = 20

    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=n_mfcc,
        n_fft=n_fft, hop_length=hop_length
    )

    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    S_db = librosa.amplitude_to_db(S, ref=np.max)

    box.clear_output()
    with box:
        print(f"📌 {title_name} Diagrams — {path}")

        fig = plt.figure(figsize=(14, 10))
        gs = fig.add_gridspec(3, 1, height_ratios=[1.3, 1.6, 1], hspace=0.32)

    
        ax0 = fig.add_subplot(gs[0, 0])
        img0 = ax0.imshow(
            mfcc,
            aspect='auto',
            origin='lower',
            cmap='seismic',      # EXACT COLOR STYLE
            extent=[0, duration, 0, n_mfcc]
        )
        ax0.set_title(f"MFCCs - {title_name}", fontsize=16)
        ax0.set_ylabel("MFCC Coefficients")
        ax0.set_xlim(0, duration)

        cbar0 = fig.colorbar(img0, ax=ax0, pad=0.01)
        cbar0.ax.set_ylabel("Amplitude")

  
        ax1 = fig.add_subplot(gs[1, 0])
        img1 = ax1.imshow(
            S_db,
            aspect='auto',
            origin='lower',
            cmap='magma',       # EXACT COLOR STYLE
            extent=[0, duration, 0, sr/2]
        )
        ax1.set_title(f"Spectrogram - {title_name}", fontsize=16)
        ax1.set_ylabel("Hz")
        ax1.set_yticks([0, 64, 128, 256, 512, 1024, 2048, 4096])

        cbar1 = fig.colorbar(img1, ax=ax1, pad=0.01)
        cbar1.ax.set_ylabel("dB")

        ax2 = fig.add_subplot(gs[2, 0])
        ax2.plot(np.linspace(0, duration, len(y)), y, color='steelblue')
        ax2.set_title(f"Waveform - {title_name}", fontsize=16)
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Amplitude")
        ax2.set_xlim(0, duration)

        plt.show()

        display(Audio(path))



def get_embedding(path):
    y, sr = librosa.load(path, sr=SAMPLE_RATE)
    t = torch.tensor(y).unsqueeze(0)
    emb = model.encode_batch(t).detach().cpu().squeeze()
    return emb.flatten()


def get_pitch(path):
    y, sr = librosa.load(path, sr=SAMPLE_RATE)
    f0 = librosa.yin(y, fmin=60, fmax=300, sr=sr)
    return np.nanmedian(f0)


def compare_fn(b):
    cmp.clear_output()

    import os
    if not (os.path.exists("sample1.wav") and os.path.exists("sample2.wav")):
        with cmp:
            print("❌ Record both samples first!")
        return

    e1 = get_embedding("sample1.wav")
    e2 = get_embedding("sample2.wav")
    sim = torch.nn.functional.cosine_similarity(e1, e2, dim=0).item()

    p1 = get_pitch("sample1.wav")
    p2 = get_pitch("sample2.wav")
    diff = abs(p1 - p2)

    with cmp:
        print("🔍 SPEAKER VERIFICATION RESULTS\n")
        print(f"🔸 Cosine Similarity: {sim:.4f}")
        print(f"🔸 Pitch1: {p1:.1f} Hz")
        print(f"🔸 Pitch2: {p2:.1f} Hz")
        print(f"🔸 Pitch Difference: {diff:.1f} Hz\n")

        if sim >= 0.75 and diff <= 45:
            print("✅ SAME SPEAKER — PERMISSION GRANTED")
        else:
            print("❌ DIFFERENT SPEAKER — PERMISSION DENIED")


btn1 = widgets.Button(description="🎤 Record Sample 1", button_style="info")
btn2 = widgets.Button(description="🎤 Record Sample 2", button_style="warning")
btn3 = widgets.Button(description="🔍 Compare", button_style="success")

btn1.on_click(lambda b: display(Javascript("recordAudio('sample1')")))
btn2.on_click(lambda b: display(Javascript("recordAudio('sample2')")))
btn3.on_click(compare_fn)

display(widgets.HBox([btn1, btn2, btn3]))

with out:
    print("🎉 READY → Record Sample 1 → Record Sample 2 → Compare")
