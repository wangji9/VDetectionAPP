import cv2
from ultralytics import YOLO
import os
import time
from datetime import datetime
import glob
from wechat_notify import send_wechat_notification
import sys
import contextlib
from wechat_notify import send_video_and_snapshot_to_wechat

@contextlib.contextmanager
def suppress_stdout():
    with open(os.devnull, 'w') as fnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = fnull
        sys.stderr = fnull
        try:
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

MODEL_PATH = 'yolov8n.pt'
CONFIDENCE_THRESHOLD = 0.6
CAMERA_INDEX = 0
DETECTIONS_FOLDER = 'detections'
VIDEO_FOLDER = 'event_videos'
VIDEO_CODEC = 'avc1'
VIDEO_EXTENSION = '.mp4'
LATEST_IMAGE_PATH = os.path.join(DETECTIONS_FOLDER, 'latest.jpg')
MAX_TOTAL_SIZE = 1 * 1024 * 1024 * 1024
MAX_SINGLE_VIDEO_SIZE = 1 * 1024 * 1024 * 1024
NO_PERSON_MAX_FRAMES = 10
UPLOAD_URL = "https://qyapi.weixin.qq.com/cgi-bin/webhook/upload_media?key=a7b71c9f-8b6f-4158-8249-663e2dbc12d4&type=file"
SEND_URL = "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=a7b71c9f-8b6f-4158-8249-663e2dbc12d4"

os.makedirs(DETECTIONS_FOLDER, exist_ok=True)
os.makedirs(VIDEO_FOLDER, exist_ok=True)

print(f"加载模型: {MODEL_PATH}")
try:
    model = YOLO(MODEL_PATH)
except Exception as e:
    print(f"加载模型时出错: {e}")
    model = YOLO('yolov8n.pt')

def detect_and_annotate(frame):
    if model is None:
        return frame
    with suppress_stdout():
        results = model(frame, classes=[0], conf=CONFIDENCE_THRESHOLD)
    return results[0].plot()

def detect_person(frame):
    if model is None:
        return False
    with suppress_stdout():
        results = model(frame, classes=[0], conf=CONFIDENCE_THRESHOLD)
    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) == 0 and box.conf[0] >= CONFIDENCE_THRESHOLD:
                return True
    return False

def get_videos_total_size():
    return sum(os.path.getsize(f) for f in glob.glob(os.path.join(VIDEO_FOLDER, '*.mp4')))

def cleanup_old_videos():
    videos = sorted(glob.glob(os.path.join(VIDEO_FOLDER, '*.mp4')), key=os.path.getctime)
    while get_videos_total_size() > MAX_TOTAL_SIZE and videos:
        os.remove(videos[0])
        print(f"已删除旧视频: {videos[0]}")
        videos.pop(0)

def is_video_valid(video_path, min_size_mb=0.2):
    if not os.path.exists(video_path):
        return False
    size_mb = os.path.getsize(video_path) / (1024 * 1024)
    if size_mb < min_size_mb:
        print(f"视频过小，疑似损坏: {video_path}")
        return False
    cap = cv2.VideoCapture(video_path)
    valid = cap.isOpened() and cap.read()[0]
    cap.release()
    if not valid:
        print(f"OpenCV无法打开视频，疑似损坏: {video_path}")
    return valid

def extract_best_person_snapshot(video_path, snapshot_path):
    """
    从视频中提取置信度最高的人的帧作为截图
    """
    cap = cv2.VideoCapture(video_path)
    best_conf = 0
    best_frame = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        with suppress_stdout():
            results = model(frame, classes=[0], conf=CONFIDENCE_THRESHOLD)
        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                if int(box.cls[0]) == 0 and conf > best_conf:
                    best_conf = conf
                    best_frame = frame.copy()
    cap.release()
    if best_frame is not None:
        cv2.imwrite(snapshot_path, best_frame)
        print(f"已保存最佳人像截图: {snapshot_path}")
    else:
        print(f"未检测到人像，未保存截图: {snapshot_path}")

def compress_video_to_target_size(input_path, output_path, target_mb=20):
    """
    用ffmpeg压缩视频到目标大小（MB），采用二次编码，兼容性好。
    """
    import subprocess
    import math
    # 估算目标比特率（以秒为单位）
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = frame_count / fps if fps > 0 else 10
    cap.release()
    target_bitrate = int((target_mb * 8 * 1024 * 1024) / duration)  # bit/s
    cmd = [
        'ffmpeg', '-y', '-i', input_path,
        '-b:v', str(target_bitrate),
        '-maxrate', str(target_bitrate),
        '-bufsize', str(target_bitrate*2),
        '-c:v', 'libx264', '-preset', 'fast', '-c:a', 'aac', '-movflags', '+faststart',
        output_path
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception as e:
        print(f"压缩视频失败: {e}")
        return False

def process_camera_stream():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
    no_person_frame_count = 0
    video_writer = None
    is_recording = False
    video_start_time = None
    video_path = None
    fps = 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    notified = False
    last_snapshot_path = None
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            has_person = detect_person(frame)
            if has_person:
                no_person_frame_count = 0
                if not is_recording:
                    cleanup_old_videos()
                    video_start_time = datetime.now().strftime('%Y%m%d_%H%M%S')
                    video_path = os.path.join(VIDEO_FOLDER, f'event_{video_start_time}{VIDEO_EXTENSION}')
                    video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
                    is_recording = True
                    print(f"开始录制: {video_path}")
                    if not notified:
                        send_wechat_notification()  # 人进入报警
                        notified = True
                if video_writer:
                    video_writer.write(frame)
                    if os.path.exists(video_path) and os.path.getsize(video_path) > MAX_SINGLE_VIDEO_SIZE:
                        print(f"单个视频超1GB，删除: {video_path}")
                        video_writer.release()
                        video_writer = None
                        is_recording = False
                        os.remove(video_path)
                        cleanup_old_videos()
                        video_start_time = datetime.now().strftime('%Y%m%d_%H%M%S')
                        video_path = os.path.join(VIDEO_FOLDER, f'event_{video_start_time}{VIDEO_EXTENSION}')
                        video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
                        is_recording = True
                        print(f"重新录制: {video_path}")
            else:
                if is_recording:
                    no_person_frame_count += 1
                    if video_writer:
                        video_writer.write(frame)
                        if os.path.exists(video_path) and os.path.getsize(video_path) > MAX_SINGLE_VIDEO_SIZE:
                            print(f"单个视频超1GB，删除: {video_path}")
                            video_writer.release()
                            video_writer = None
                            is_recording = False
                            os.remove(video_path)
                            cleanup_old_videos()
                            video_start_time = datetime.now().strftime('%Y%m%d_%H%M%S')
                            video_path = os.path.join(VIDEO_FOLDER, f'event_{video_start_time}{VIDEO_EXTENSION}')
                            video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
                            is_recording = True
                            print(f"重新录制: {video_path}")
                    if no_person_frame_count == NO_PERSON_MAX_FRAMES:
                        send_wechat_notification(msg="人已经离开")  # 人离开报警
                    if no_person_frame_count >= NO_PERSON_MAX_FRAMES:
                        is_recording = False
                        if video_writer:
                            video_writer.release()
                            video_writer = None
                            print(f"录制结束: {video_path}")
                            # 检查视频有效性
                            if video_path and not is_video_valid(video_path):
                                os.remove(video_path)
                                print(f"已删除损坏视频: {video_path}")
                            else:
                                # 录制正常，提取最佳人像截图
                                snapshot_path = os.path.join(DETECTIONS_FOLDER, f'{os.path.splitext(os.path.basename(video_path))[0]}.jpg')
                                extract_best_person_snapshot(video_path, snapshot_path)
                                # 压缩视频到20MB以内
                                compressed_path = video_path.replace('.mp4', '_compressed.mp4')
                                if compress_video_to_target_size(video_path, compressed_path, target_mb=20):
                                    os.replace(compressed_path, video_path)
                                    # 推送压缩后的视频
                                    send_video_and_snapshot_to_wechat(UPLOAD_URL, SEND_URL, video_path, snapshot_path)
                                else:
                                    # 压缩失败则推送原视频
                                    send_video_and_snapshot_to_wechat(UPLOAD_URL, SEND_URL, video_path, snapshot_path)
                        notified = False
    except Exception as e:
        print(f"摄像头录制异常: {e}")
    finally:
        cap.release()
        if video_writer:
            video_writer.release()
            if video_path and not is_video_valid(video_path):
                os.remove(video_path)
                print(f"已删除损坏视频: {video_path}")

