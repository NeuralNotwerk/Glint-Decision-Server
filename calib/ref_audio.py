"""Audio in the reference scripts (media_ref.py, vision_ref.py): a clip of a request in gds's JSON as the release takes it.

A 16-bit WAV file goes to the release as its path, read by its own reader. Anything else (other sample widths,
compressed formats) is decoded here by the machine's ffmpeg to float32 at the clip's own rate and channels and handed
over as a waveform: the release would need torchcodec or librosa for it, and its own mixing and resampling are what is
compared. Bytes given inline are written to a temporary file first."""
import base64, json, os, subprocess, tempfile, wave
import numpy as np

KEYS = ("path", "data", "base64", "data_base64", "url", "audio", "audio_url", "input_audio")
_kept = tempfile.TemporaryDirectory()


def is_audio(x):
    return (isinstance(x, dict) and x.get("type") in ("audio", "audio_url", "input_audio")) or (isinstance(x, str) and x.lower().startswith("data:audio/"))


def clip(media, item, media_dir):
    if isinstance(item, str): item = {"data": item}
    key = next(k for k in KEYS if k in item)
    value = item[key]
    if isinstance(value, dict): value = value.get("url") or value.get("data")
    if key == "path":
        path = os.path.join(media_dir, value)
    else:
        path = os.path.join(_kept.name, f"{len(os.listdir(_kept.name))}.wav")
        with open(path, "wb") as f: f.write(base64.b64decode(value.split(",", 1)[1] if value.startswith("data:") else value, validate=True))
    try:
        with wave.open(path, "rb") as f: plain = f.getsampwidth() == 2
    except (wave.Error, EOFError):
        plain = False
    if plain and path.endswith(".wav"): return media.Media("audio", path)
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels", "-of", "json", path],
                                      capture_output=True, check=True).stdout)["streams"][0]
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", "0:a:0", "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1"], capture_output=True, check=True).stdout
    samples = np.frombuffer(raw, dtype="<f4").reshape(-1, probe["channels"]).T
    return media.Media("audio", samples[0] if len(samples) == 1 else samples, sampling_rate=int(probe["sample_rate"]))


def questions(media, asked, media_dir):
    """The questions with their spoken instructions as the release's `Media`, and those clips in order."""
    out, clips = {}, []
    for name, q in asked.items():
        if isinstance(q.get("instructions"), dict):
            clips.append(clip(media, q["instructions"], media_dir)); q = {**q, "instructions": clips[-1]}
        out[name] = q
    return out, clips
