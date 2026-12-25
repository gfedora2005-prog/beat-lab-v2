import re
from pathlib import Path

p = Path("gemini-code-1798135177413.py")
src = p.read_text(encoding="utf-8")

if "t_frames = librosa.feature.tempo" in src:
print("ALREADY_PATCHED")
else:
pattern = re.compile(r"(?m)^([ \t]*)([^\r\n]*librosa\.feature\.tempo\([^\r\n]*\)\[0\][^\r\n]*)$")
m = pattern.search(src)
if not m:
    raise SystemExit("TEMPO_LINE_NOT_FOUND")
indent = m.group(1)
replacement = (
    f"{indent}t_frames = librosa.feature.tempo(y=y, sr=sr, aggregate=None)\n"
    f"{indent}tempo = float(np.median(t_frames))"
)
src = pattern.sub(replacement, src, count=1)
p.write_text(src, encoding="utf-8")
print("BPM_UPDATED")
