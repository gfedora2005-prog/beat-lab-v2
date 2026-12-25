import tempfile
from pathlib import Path
import numpy as np
import librosa
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="BeatLab Analyzer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def estimate_key(y: np.ndarray, sr: int) -> tuple[str, str, float]:
    y_harmonic, _ = librosa.effects.hpss(y)
    chroma = librosa.feature.chroma_cqt(y=y_harmonic, sr=sr)
    vec = chroma.mean(axis=1)
    if np.linalg.norm(vec) == 0:
        return "Cm", 0.0

    vec = (vec - vec.mean()) / (vec.std() + 1e-8)
    best_key = "Cm"
    best_score = -1.0

    for root in range(12):
        rot = np.roll(vec, -root)
        maj = float(np.corrcoef(rot, MAJOR_PROFILE)[0, 1])
        if maj > best_score:
            best_score = maj
            best_key = NOTE_NAMES[root]
        min_s = float(np.corrcoef(rot, MINOR_PROFILE)[0, 1])
        if min_s > best_score:
            best_score = min_s
            best_key = f"{NOTE_NAMES[root]}m"

    confidence = max(0.0, min(1.0, (best_score + 0.3) / 1.1))
    rel_map = {"C": "Am", "Am": "C", "G": "Em", "Em": "G", "D": "Bm", "Bm": "D", "A": "F#m", "F#m": "A", "E": "C#m", "C#m": "E", "B": "G#m", "G#m": "B", "F#": "D#m", "D#m": "F#", "Gb": "Ebm", "Ebm": "Gb", "Db": "Bbm", "Bbm": "Db", "Ab": "Fm", "Fm": "Ab", "Eb": "Cm", "Cm": "Eb", "Bb": "Gm", "Gm": "Bb", "F": "Dm", "Dm": "F"}
    return best_key, rel_map.get(best_key, ""), round(confidence, 2)


@app.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)

    try:
        y, sr = librosa.load(tmp_path, sr=22050, mono=True, duration=120.0)
        if y.size < sr:
            raise HTTPException(status_code=400, detail="Слишком короткий файл")

        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        t_frames = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, aggregate=None)
        tempo_med = float(np.median(t_frames))
        _, beat_frames = librosa.beat.beat_track(y=y, sr=sr, onset_envelope=onset_env)
        beat_times = librosa.frames_to_time(beat_frames, sr=sr)
        diffs = np.diff(beat_times)
        diffs = diffs[(diffs > 0.22) & (diffs < 1.35)]
        tempo_beat = float(60.0 / np.median(diffs)) if diffs.size >= 3 else tempo_med
        tempo = (tempo_med + tempo_beat) / 2.0 if abs(tempo_med - tempo_beat) <= 3.5 else tempo_med
        bpm_round = int(round(tempo))

        candidates = sorted({x for x in (int(round(bpm_round * 0.5)), int(round(bpm_round * (2.0 / 3.0))), bpm_round, int(round(bpm_round * 1.5)), int(round(bpm_round * 2))) if 45 <= x <= 240})
        candidates = [c for c in candidates if 50 <= c <= 210]

        key, relative_key, key_conf = estimate_key(y, sr)
        return {
            "bpm": bpm_round,
            "bpm_candidates": candidates,
            "key": key,
            "relative_key": relative_key,
            "key_confidence": key_conf,
        }
    finally:
        tmp_path.unlink(missing_ok=True)