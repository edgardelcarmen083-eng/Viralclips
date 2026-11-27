from pathlib import Path
import textwrap, zipfile, os

root = Path("/mnt/data/viralclip_ai_2")
(root / "app").mkdir(parents=True, exist_ok=True)
(root / "static").mkdir(parents=True, exist_ok=True)

files = {
"requirements.txt": """fastapi==0.115.12
uvicorn[standard]==0.34.2
python-multipart==0.0.20
faster-whisper==1.1.1
""",
"render.yaml": """services:
  - type: web
    name: viralclip-ai
    runtime: docker
    plan: starter
    dockerfilePath: ./Dockerfile
    envVars:
      - key: PORT
        value: 10000
""",
"Dockerfile": """FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PORT=10000
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT}
""",
"app/main.py": r'''import os, re, uuid, shutil, subprocess
from pathlib import Path
from typing import List
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
UPLOADS = DATA / "uploads"
OUTPUTS = DATA / "outputs"
for p in (UPLOADS, OUTPUTS):
    p.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="ViralClip AI 2.0")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

@app.get("/", response_class=HTMLResponse)
def home():
    return (BASE / "static" / "index.html").read_text(encoding="utf-8")

def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-2500:])
    return p.stdout

def get_duration(path: Path) -> float:
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=noprint_wrappers=1:nokey=1", str(path)])
    return float(out.strip())

def transcribe(path: Path):
    try:
        from faster_whisper import WhisperModel
        model_name = os.getenv("WHISPER_MODEL", "base")
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        segments, _ = model.transcribe(str(path), vad_filter=True, word_timestamps=False)
        return [{"start": float(s.start), "end": float(s.end), "text": s.text.strip()}
                for s in segments if s.text.strip()]
    except Exception as e:
        raise RuntimeError("No se pudo iniciar la transcripción IA. Revisa memoria y dependencias: " + str(e))

def choose_windows(segments, duration, count=10, clip_len=45):
    # Rank transcript windows by speech density and useful duration.
    if duration <= 0:
        raise RuntimeError("El video no tiene una duración válida.")
    if not segments:
        step = max(1, duration / count)
        return [(max(0, i*step), min(duration, i*step + min(clip_len, duration))) for i in range(count)]
    candidates = []
    step = max(5, clip_len // 3)
    starts = [max(0, s["start"] - 5) for s in segments]
    for start in starts:
        end = min(duration, start + clip_len)
        if end - start < 8:
            continue
        words = sum(len(x["text"].split()) for x in segments if x["start"] < end and x["end"] > start)
        covered = sum(max(0, min(end, x["end"]) - max(start, x["start"])) for x in segments
                      if x["start"] < end and x["end"] > start)
        score = words + covered * 0.6
        candidates.append((score, start, end))
    candidates.sort(reverse=True)
    chosen = []
    for score, start, end in candidates:
        if all(abs(start - old[0]) > clip_len * 0.65 for old in chosen):
            chosen.append((start, end))
        if len(chosen) == count:
            break
    if len(chosen) < count:
        for i in range(count * 3):
            start = max(0, min(duration - 1, i * max(1, duration / (count*3))))
            if all(abs(start-old[0]) > 10 for old in chosen):
                chosen.append((start, min(duration, start + clip_len)))
            if len(chosen) == count:
                break
    return sorted(chosen[:count])

def srt_time(seconds):
    ms = int(seconds * 1000)
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

def make_srt(segments, start, end, dest):
    lines, n = [], 1
    for seg in segments:
        a, b = max(start, seg["start"]), min(end, seg["end"])
        if b <= a:
            continue
        lines += [str(n), f"{srt_time(a-start)} --> {srt_time(b-start)}", seg["text"], ""]
        n += 1
    dest.write_text("\n".join(lines), encoding="utf-8")

@app.post("/api/process")
async def process_video(video: UploadFile = File(...)):
    suffix = Path(video.filename or "video.mp4").suffix.lower()
    if suffix not in {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}:
        raise HTTPException(400, "Formato no compatible. Sube MP4, MOV, MKV o WEBM.")
    job = uuid.uuid4().hex[:10]
    source = UPLOADS / f"{job}{suffix}"
    try:
        with source.open("wb") as f:
            shutil.copyfileobj(video.file, f)
        if source.stat().st_size > 1_500_000_000:
            raise HTTPException(413, "El archivo supera el límite de 1.5 GB.")
        duration = get_duration(source)
        if duration < 10:
            raise HTTPException(400, "El video debe durar al menos 10 segundos.")
        segments = transcribe(source)
        windows = choose_windows(segments, duration, 10, 45)
        results = []
        for i, (start, end) in enumerate(windows, 1):
            srt = OUTPUTS / f"{job}_{i}.srt"
            out = OUTPUTS / f"{job}_clip_{i:02}.mp4"
            make_srt(segments, start, end, srt)
            # 9:16 center crop, burned-in captions when transcript exists.
            vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
            if srt.stat().st_size:
                safe_srt = str(srt).replace("\\", "/").replace(":", r"\:")
                vf += f",subtitles='{safe_srt}':force_style='FontName=Arial,FontSize=18,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=3,Alignment=2,MarginV=120'"
            run(["ffmpeg", "-y", "-ss", str(start), "-i", str(source), "-t", str(end-start),
                 "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                 "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out)])
            results.append({"name": f"Clip {i}", "url": f"/api/download/{out.name}",
                            "start": round(start,1), "end": round(end,1)})
        return {"message": "Clips creados", "clips": results}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))
    finally:
        await video.close()

@app.get("/api/download/{filename}")
def download(filename: str):
    if not re.fullmatch(r"[a-f0-9]{10}_clip_\d{2}\.mp4", filename):
        raise HTTPException(400, "Nombre de archivo inválido.")
    path = OUTPUTS / filename
    if not path.exists():
        raise HTTPException(404, "El clip ya no está disponible.")
    return FileResponse(path, media_type="video/mp4", filename=filename)
''',
"static/index.html": r'''<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="theme-color" content="#101323"><title>ViralClip AI 2.0</title>
<style>
:root{--bg:#0d1020;--panel:#191e34;--line:#343c5a;--pink:#ff4f9a;--cyan:#62e4e0;--txt:#f5f6ff;--muted:#aab1ca}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 90% 0,#34204d,transparent 35%),var(--bg);color:var(--txt);font:16px system-ui}main{max-width:850px;margin:auto;padding:25px 16px 60px}.brand{font-weight:850;font-size:20px;margin-bottom:34px}.brand span{color:var(--cyan)}h1{font-size:clamp(34px,7vw,52px);line-height:1.05;margin:0 0 12px}h1 em{color:var(--pink);font-style:normal}.lead{color:var(--muted);margin-bottom:26px}.card{background:var(--panel);border:1px solid var(--line);border-radius:20px;padding:20px;margin:15px 0}.label{display:block;font-weight:750;margin-bottom:9px}.field{width:100%;padding:14px;background:#101528;border:1px solid #414a6b;border-radius:12px;color:white;font-size:15px}.btn{border:0;border-radius:12px;padding:13px 17px;font-weight:800;cursor:pointer}.primary{background:linear-gradient(100deg,var(--pink),#925cff);color:white}.muted{color:var(--muted);font-size:12px}.upload{padding:22px;border:1px dashed #687394;border-radius:14px;background:#111629}.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:13px}.status{display:none;margin-top:14px;background:#28213c;padding:13px;border-radius:12px;color:#f4e2ff;white-space:pre-wrap}.clip{display:flex;justify-content:space-between;gap:10px;align-items:center;padding:12px 0;border-bottom:1px solid var(--line)}a{color:var(--cyan)}.notice{background:#111629;border-left:3px solid var(--cyan);padding:12px;border-radius:8px;color:#cbd1e5;font-size:13px;margin-top:16px}footer{text-align:center;color:#7e87a5;font-size:12px;margin-top:28px}
</style></head><body><main>
<div class="brand">✂️ ViralClip <span>AI 2.0</span></div>
<h1>Tu LIVE. Tus mejores <em>clips.</em></h1><p class="lead">Sube un video que tengas permiso para reutilizar y genera hasta 10 clips verticales con subtítulos.</p>
<section class="card"><label class="label" for="yt">Enlace de YouTube (acceso informativo)</label><input class="field" id="yt" placeholder="https://youtube.com/watch?v=..."><p class="muted">El enlace no se descarga automáticamente. Para procesar un LIVE, sube una copia del video que tengas derecho a utilizar.</p><button class="btn" style="background:#29314d;color:white" id="open">Abrir LIVE ↗</button></section>
<section class="card"><label class="label">Selecciona el archivo de video</label><div class="upload"><input id="video" type="file" accept="video/*"><p class="muted" id="fileinfo">MP4, MOV, MKV o WEBM · Máximo 1.5 GB</p></div><div class="row"><button class="btn primary" id="go">Crear mis 10 clips ✨</button><span class="muted">Formato 9:16 · aprox. 45 s por clip</span></div><div class="status" id="status"></div></section>
<section class="card"><b>Resultados</b><div id="results" class="muted" style="margin-top:10px">Tus clips aparecerán aquí cuando termine el procesamiento.</div><div class="notice">La transcripción usa un modelo Whisper instalado en el servidor. El primer procesamiento puede tardar y requiere suficiente memoria. Los archivos se guardan temporalmente en el servidor.</div></section>
<footer>ViralClip AI 2.0 · Procesamiento en servidor</footer></main>
<script>
const file=document.getElementById('video'),status=document.getElementById('status'),results=document.getElementById('results');
file.onchange=()=>document.getElementById('fileinfo').textContent=file.files[0]?file.files[0].name+' · '+(file.files[0].size/1048576).toFixed(1)+' MB':'MP4, MOV, MKV o WEBM · Máximo 1.5 GB';
document.getElementById('open').onclick=()=>{let s=document.getElementById('yt').value.trim();if(!s){alert('Pega primero un enlace de YouTube.');return}try{let u=new URL(s);if(!['youtube.com','www.youtube.com','m.youtube.com','youtu.be'].includes(u.hostname))throw 0;window.open(u.href,'_blank','noopener')}catch(e){alert('Enlace de YouTube no válido.')}};
document.getElementById('go').onclick=async()=>{if(!file.files[0]){alert('Selecciona un video primero.');return}let fd=new FormData();fd.append('video',file.files[0]);status.style.display='block';status.textContent='Subiendo video y generando transcripción con IA… Esto puede tardar varios minutos.';results.textContent='Procesando…';document.getElementById('go').disabled=true;try{let r=await fetch('/api/process',{method:'POST',body:fd});let data=await r.json();if(!r.ok)throw new Error(data.detail||'Error al procesar');results.innerHTML='';data.clips.forEach(c=>{let d=document.createElement('div');d.className='clip';let t=document.createElement('span');t.textContent=c.name+' · '+c.start+'s–'+c.end+'s';let a=document.createElement('a');a.href=c.url;a.textContent='Descargar MP4';a.download='';d.append(t,a);results.append(d)});status.textContent='¡Listo! Se generaron '+data.clips.length+' clips.'}catch(e){status.textContent='No se pudo completar: '+e.message;results.textContent='No hay clips todavía.'}finally{document.getElementById('go').disabled=false}};
</script></body></html>''',
"README.md": """# ViralClip AI 2.0

Aplicación web de ejemplo desplegable con FastAPI + FFmpeg + faster-whisper.

## Qué hace
- Acepta un archivo de video subido por el usuario.
- Transcribe el audio con faster-whisper.
- Selecciona hasta 10 ventanas de clips priorizando segmentos con más habla.
- Recorta cada clip a 9:16 y quema subtítulos en el video.
- Ofrece descarga MP4.

## Limitación importante sobre YouTube
El campo de YouTube solo abre el enlace. No descarga el contenido desde YouTube. La API oficial de YouTube no proporciona el archivo de video para descargar. Para procesar una repetición, exporta/obtén una copia mediante una función autorizada por YouTube o por el titular y súbela aquí. Usa solo contenido propio o con permiso.

## Ejecutar localmente
Requiere Python 3.11+, FFmpeg y FFprobe instalados.

```bash
python -m venv .venv
# Windows: .venv\\\\Scripts\\\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Abre http://127.0.0.1:8000

El modelo Whisper `base` se descargará la primera vez. En servidores con poca memoria puede ser necesario cambiar `WHISPER_MODEL=tiny` o usar un servidor con más RAM.

## Desplegar
Incluye `Dockerfile` y `render.yaml` como punto de partida para Render. Crea un servicio web desde este repositorio. El plan gratuito de algunos hosts puede dormir, tener límites de CPU/RAM/almacenamiento y no ser adecuado para procesar videos grandes. Para producción configura almacenamiento persistente, límites de subida, limpieza automática de archivos y autenticación.

## Seguridad y privacidad
Esta es una base funcional, no un servicio endurecido para producción. Añade autenticación, límites de uso, cuotas, eliminación programada de archivos, protección CSRF y supervisión antes de ofrecerlo públicamente. Los archivos subidos quedan en el disco del servidor hasta que se eliminen.
"""
}
for name, content in files.items():
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")

zip_path = Path("/mnt/data/viralclip_ai_2.0_project.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in root.rglob("*"):
        if p.is_file():
            z.write(p, p.relative_to(root.parent))
print(f"Created {zip_path} ({zip_path.stat().st_size} bytes) with {len(files)} files")
