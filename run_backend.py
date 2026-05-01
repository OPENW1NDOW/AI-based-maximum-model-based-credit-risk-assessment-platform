"""
后端服务启动脚本
运行命令: python run_backend.py
"""
import uvicorn


if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=9000,
        reload=False,  # 禁用热重载以排查问题
        log_level="info"
    )
