"""
FastAPI主应用入口
"""
from dotenv import load_dotenv
load_dotenv()  # 加载.env文件

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.api import predict, explain, analysis, history

app = FastAPI(
    title="银行信贷风险评估平台API",
    description="基于AI大模型的信贷风险评估与解释API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict.router, prefix="/api/predict", tags=["预测"])
app.include_router(explain.router, prefix="/api/explain", tags=["解释"])
app.include_router(analysis.router, prefix="/api/analysis", tags=["分析"])
app.include_router(history.router, prefix="/api/history", tags=["历史记录"])

@app.get("/")
async def root():
    return {
        "message": "银行信贷风险评估平台API",
        "version": "1.0.0",
        "docs": "/docs"
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy"}
