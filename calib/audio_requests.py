"""Test clips and requests for the audio path (media_ref.py, vision_ref.py, `gds media`, `gds vision`, `gds check`).

  audio_requests.py OUT_DIR [SPEECH_FILE...]

Writes OUT_DIR/clips and OUT_DIR/requests.jsonl (gds's JSON; `path` is under OUT_DIR/clips). The clips are made here:
silence, tones, sweeps and noise at the usual rates, one and two channels, every sample width, lengths from one sample
to five minutes, and the compressed formats ffmpeg writes. SPEECH_FILE: recordings of speech to add, whole and cut."""
import json, os, subprocess, sys, wave
import numpy as np
out = sys.argv[1]; clips = os.path.join(out, "clips"); os.makedirs(clips, exist_ok=True)
rng = np.random.default_rng(5)


def wav(name, x, rate):
    x = np.atleast_2d(x)
    with wave.open(os.path.join(clips, name + ".wav"), "wb") as f:
        f.setnchannels(len(x)); f.setsampwidth(2); f.setframerate(rate)
        f.writeframes((np.clip(x, -1, 1) * 32767).round().astype("<i2").T.tobytes())
    return name + ".wav"


def ffmpeg(name, source, *args):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", os.path.join(clips, source), *args, os.path.join(clips, name)], check=True)
    return name


t = lambda s, rate: np.arange(int(s * rate)) / rate
tone = lambda s, rate, hz=440.0, a=0.5: a * np.sin(2 * np.pi * hz * t(s, rate))
sweep = lambda s, rate: 0.4 * np.sin(2 * np.pi * (80 * t(s, rate) + (0.4 * rate - 80) / (2 * s) * t(s, rate) ** 2))
voice = lambda s, rate: sum(tone(s, rate, 120.0 * k, 0.3 / k) for k in range(1, 12)) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t(s, rate))) + 0.01 * rng.standard_normal(int(s * rate))
names = [wav("silence", np.zeros(16000), 16000), wav("one_sample", np.array([0.5]), 16000), wav("ms5", tone(0.005, 16000), 16000),
         wav("n400", voice(0.025, 16000), 16000), wav("n401", rng.standard_normal(401) * 0.1, 16000), wav("one_sample_48k", np.array([0.5]), 48000)]
for rate in (8000, 11025, 16000, 22050, 44100, 48000, 96000):
    names += [wav(f"voice_{rate}", voice(1.7, rate), rate), wav(f"tone_{rate}", tone(0.7, rate), rate)]
names += [wav("noise", rng.standard_normal(40000) * 0.2, 16000), wav("sweep_44100", sweep(3, 44100), 44100),
          wav("stereo_44100", np.stack([voice(1.3, 44100), tone(1.3, 44100, 1000)]), 44100), wav("stereo_16000", np.stack([tone(1, 16000), -tone(1, 16000)]), 16000),
          wav("quiet", voice(2, 16000) * 1e-3, 16000), wav("half_silent", np.concatenate([np.zeros(16000), voice(1, 16000)]), 16000),
          wav("s41", voice(41.3, 16000), 16000), wav("s300", np.tile(voice(30, 16000), 10), 16000)]
names += [ffmpeg("w24.wav", "voice_44100.wav", "-c:a", "pcm_s24le"), ffmpeg("w8.wav", "voice_8000.wav", "-c:a", "pcm_u8"),
          ffmpeg("w32.wav", "voice_44100.wav", "-c:a", "pcm_s32le"), ffmpeg("wf32.wav", "stereo_44100.wav", "-c:a", "pcm_f32le")]
for ext, args in (("mp3", ["-b:a", "96k"]), ("flac", []), ("ogg", ["-c:a", "libvorbis"]), ("opus", ["-c:a", "libopus"]), ("m4a", ["-c:a", "aac"]), ("aac", ["-c:a", "aac"]), ("webm", ["-c:a", "libopus"])):
    names.append(ffmpeg(f"z_{ext}.{ext}", "stereo_44100.wav", *args))
speech = []
for i, f in enumerate(sys.argv[2:]):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", f, "-t", "60", "-c:a", "pcm_s16le", os.path.join(clips, f"speech{i}.wav")], check=True)
    speech += [f"speech{i}.wav", ffmpeg(f"speech{i}_8k.wav", f"speech{i}.wav", "-ar", "8000", "-ac", "1", "-t", "6", "-c:a", "pcm_s16le"),
               ffmpeg(f"speech{i}_4s.wav", f"speech{i}.wav", "-t", "4", "-c:a", "pcm_s16le")]
audio = lambda n: {"type": "audio", "path": n}
ask = {"speech": {"type": "noul", "instructions": "Does someone speak in the recording?"},
       "kind": {"type": "choice", "instructions": "What is heard?", "criteria": {"speech": "A person talking", "music": "Music", "tone": "A steady tone", "noise": "Noise", "silence": "Nothing"}},
       "loud": {"type": "score", "instructions": "How loud is it?", "criteria": ["Silent", "Quiet", "Loud"]}}
rows = [{"id": n.replace(".", "_"), "request": {"state": None, "media": [audio(n)], "questions": ask}} for n in names + speech]
said = speech[-1] if speech else "voice_16000.wav"
rows += [{"id": "with_text", "request": {"state": "A call to the support line.", "media": [audio(said)], "questions": ask}},
         {"id": "two_clips", "request": {"state": {"calls": 2}, "media": [audio("voice_8000.wav"), audio(said), audio("ms5.wav")], "questions": {"same": {"type": "noul", "instructions": "Are the recordings the same?"}}}},
         {"id": "spoken", "request": {"state": "The door is open. The window is closed.", "questions": {"a": {"type": "noul", "instructions": audio(said)}}}},
         {"id": "spoken_mixed", "request": {"state": "The door is open.", "media": [audio("tone_16000.wav")], "questions": {
             "text": ask["speech"], "aloud": {"type": "choice", "instructions": audio(said), "criteria": {"yes": None, "no": None, "unsure": "Not said"}},
             "level": {"type": "score", "instructions": audio("voice_44100.wav"), "criteria": ["low", "mid", "high"]},
             "many": {"type": "choice", "multiple": True, "instructions": audio("noise.wav"), "criteria": {"red": None, "green": "The green one"}},
             "count": {"type": "number", "range": [0, 10], "instructions": audio(said)}}}},
         {"id": "spoken_20", "request": {"state": "Twenty questions.", "media": [audio("ms5.wav")], "questions":
             {f"q{i}": {"type": "noul", "instructions": audio("voice_8000.wav") if i in (3, 15, 17) else f"Is it number {i}?"} for i in range(20)}}},
         {"id": "bad_empty_questions", "request": {"state": "x", "media": [audio("ms5.wav")], "questions": {"q": {"type": "noul", "instructions": " "}}}}]
with open(os.path.join(out, "requests.jsonl"), "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(len(rows), "requests,", len(os.listdir(clips)), "clips")
