import requests
import socket
from datetime import datetime
import json
import os

WEBHOOK_URL = "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=a7b71c9f-8b6f-4158-8249-663e2dbc12d4"
SERVER_PORT = 5001


def get_local_ip():
    """自动获取本机局域网IP地址"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = '127.0.0.1'
    finally:
        s.close()
    return ip


def send_wechat_notification(msg=None):
    """
    检测到有人时推送企业微信消息，支持自定义报警内容，仅包含文字和端口地址。
    """
    ip = get_local_ip()
    server_url = f"http://{ip}:{SERVER_PORT}"
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    if msg is None:
        text = f"⚠️ 检测到有人进入监控区域！\n时间: {now}\n访问地址: {server_url}"
    else:
        text = f"⚠️ {msg}\n时间: {now}\n访问地址: {server_url}"
    data = {
        "msgtype": "text",
        "text": {
            "content": text
        }
    }
    try:
        resp = requests.post(WEBHOOK_URL, json=data, timeout=5)
        if resp.status_code == 200:
            print("企业微信消息已推送")
        else:
            print(f"推送失败: {resp.text}")
    except Exception as e:
        print(f"推送异常: {e}")

def send_file_to_wechat(upload_url, send_url, file_path):
    """上传文件到企业微信机器人并发送"""
    import requests
    file_name = os.path.basename(file_path)
    with open(file_path, "rb") as f:
        response = requests.post(upload_url, files={"media": (file_name, f)})
        response_data = response.json()
        media_id = response_data.get("media_id")
    payload = {"msgtype": "file", "file": {"media_id": media_id}}
    headers = {"Content-Type": "application/json"}
    response = requests.post(send_url, data=json.dumps(payload), headers=headers)
    return response

def send_video_and_snapshot_to_wechat(upload_url, send_url, video_path, snapshot_path):
    """
    先发视频，再发图片（置信度最高截图）到企业微信机器人
    """
    send_file_to_wechat(upload_url, send_url, video_path)
    send_file_to_wechat(upload_url, send_url, snapshot_path)

if __name__ == "__main__":
    send_wechat_notification()
