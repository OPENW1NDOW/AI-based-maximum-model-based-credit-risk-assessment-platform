# 银行信贷风险评估平台

基于 `FastAPI + React + LightGBM/XGBoost + 评分卡` 的银行信贷风险评估项目。

## 当前目录结构

```text
.
├─ backend/                 # 后端 API、模型加载、特征处理、历史记录
├─ frontend/                # 前端页面与接口调用
├─ scripts/                 # 数据处理与训练脚本
├─ artifacts/
│  ├─ raw/                  # 原始数据集
│  ├─ processed/            # 处理后的数据与图表产物
│  └─ models/               # 训练好的模型与元数据
├─ tests/                   # 冒烟测试与特征处理测试
├─ docs/                    # API 文档与测试用例文档
├─ tools/                   # 一次性维护工具
├─ config/                  # 配置文件
├─ run_backend.py           # 后端启动入口
├─ requirements.txt         # Python 依赖
└─ .env.example             # 环境变量示例
```

## 运行后端

```powershell
.\.venv\Scripts\python.exe run_backend.py
```

默认地址：`http://localhost:9000`

## 运行前端

```powershell
cd frontend
npm run dev
```

## 训练脚本

按顺序执行：

```powershell
cd scripts
python 01_data_exploration.py
python 02_feature_engineering.py
python 03_train_default_model.py
python 05_build_scorecard.py
```

训练输入输出位置：

- 原始数据：`artifacts/raw/`
- 处理中间结果：`artifacts/processed/`
- 模型文件：`artifacts/models/`

## 测试

```powershell
.\.venv\Scripts\python.exe tests\feature_processor_test.py
.\.venv\Scripts\python.exe tests\api_smoke_test.py
```

简单健康检查：

```powershell
.\.venv\Scripts\python.exe tests\simple_health_test.py
```

## 文档

- API 文档：`docs/api_documentation.md`
- 测试用例：`docs/test_cases.md`

## 说明

- `artifacts/` 下内容属于训练产物和数据资产，不建议手动散放到根目录。
- `tools/fix_model_files.py` 是模型兼容性修复工具，日常运行不需要。
- 项目里原先的重复文档、日志、废弃脚本和无关辅助目录已经清理。
