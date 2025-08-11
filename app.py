from fastapi import FastAPI, Request, Response, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import os
import time
import re
from detector import detect_and_annotate, process_camera_stream
import threading

app = FastAPI()

# 静态文件和模板
app.mount("/detections", StaticFiles(directory="detections"), name="detections")
app.mount("/event_videos", StaticFiles(directory="event_videos"), name="event_videos")
templates = Jinja2Templates(directory="templates")

VIDEO_FOLDER = os.path.abspath('event_videos')

@app.on_event("startup")
def start_bg_thread():
    t = threading.Thread(target=process_camera_stream, daemon=True)
    t.start()

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/videos")
def get_video_list():
    if not os.path.exists(VIDEO_FOLDER):
        return {"videos": []}
    video_files = [f for f in os.listdir(VIDEO_FOLDER) if f.lower().endswith('.mp4')]
    video_files.sort(key=lambda x: os.path.getctime(os.path.join(VIDEO_FOLDER, x)), reverse=True)
    videos = []
    for filename in video_files:
        filepath = os.path.join(VIDEO_FOLDER, filename)
        creation_time = os.path.getctime(filepath)
        file_size = os.path.getsize(filepath) / (1024 * 1024)
        # 自动关联截图
        base = os.path.splitext(filename)[0]
        snapshot_path = os.path.join('detections', f'{base}.jpg')
        abs_snapshot_path = os.path.join('detections', f'{base}.jpg')
        if not os.path.exists(abs_snapshot_path):
            snapshot_url = '/detections/default.jpg'
        else:
            snapshot_url = f'/detections/{base}.jpg'
        videos.append({
            'filename': filename,
            'url': f'/video/{filename}',
            'creation_time': time.ctime(creation_time),
            'size_mb': round(file_size, 2),
            'snapshot_url': snapshot_url
        })
    return {"videos": videos}

@app.get("/video/{filename}")
def get_video(filename: str, request: Request):
    video_path = os.path.join(VIDEO_FOLDER, filename)
    if not os.path.exists(video_path) or not filename.lower().endswith('.mp4'):
        raise HTTPException(status_code=404, detail="Video not found")
    range_header = request.headers.get('range')
    size = os.path.getsize(video_path)
    if not range_header:
        def iterfile():
            with open(video_path, 'rb') as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    yield chunk
        headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(size),
            "Content-Type": "video/mp4"
        }
        return StreamingResponse(iterfile(), status_code=200, headers=headers)
    m = re.search(r'bytes=(\d+)-(\d*)', range_header)
    byte1, byte2 = 0, None
    if m:
        g = m.groups()
        byte1 = int(g[0])
        if g[1]:
            byte2 = int(g[1])
    if byte2 is not None:
        length = byte2 - byte1 + 1
    else:
        length = size - byte1
        byte2 = byte1 + length - 1
    def iterfile():
        with open(video_path, 'rb') as f:
            f.seek(byte1)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                yield chunk
                remaining -= len(chunk)
    headers = {
        "Content-Range": f"bytes {byte1}-{byte2}/{size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(length),
        "Content-Type": "video/mp4"
    }
    return StreamingResponse(iterfile(), status_code=206, headers=headers)

@app.get("/status")
def get_status():
    video_count = 0
    if os.path.exists(VIDEO_FOLDER):
        video_count = len([f for f in os.listdir(VIDEO_FOLDER) if f.lower().endswith('.mp4')])
    return {"video_count": video_count}