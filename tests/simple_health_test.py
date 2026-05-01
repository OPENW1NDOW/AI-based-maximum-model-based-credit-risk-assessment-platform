"""Very small health-check helper."""

import time

import requests

print("等待后端启动...")
time.sleep(5)

print("测试健康检查...")
try:
    response = requests.get("http://localhost:9000/health", timeout=10)
    print(f"状态码: {response.status_code}")
    print(f"响应: {response.json()}")
except Exception as exc:
    print(f"错误: {exc}")
