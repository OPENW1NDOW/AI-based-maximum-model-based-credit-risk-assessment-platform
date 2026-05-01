# API 接口文档

## 基础信息

- 基础URL: `http://localhost:9000`
- 内容类型: `application/json`
- 字符编码: `UTF-8`

## 接口列表

### 1. 预测接口

#### 1.1 违约预测

**接口**: `POST /api/predict/default`

**描述**: 预测贷款申请的违约概率和风险等级，使用LightGBM（XGBoost备用）+ WOE评分卡

**请求体**:
```json
{
  "person_age": 35,
  "person_income": 65000,
  "person_home_ownership": "RENT",
  "person_emp_length": 8.0,
  "loan_intent": "DEBTCONSOLIDATION",
  "loan_grade": "B",
  "loan_amnt": 15000,
  "loan_int_rate": 10.5,
  "loan_percent_income": 0.23,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 8
}
```

**响应**:
```json
{
  "default_probability": 0.2134,
  "risk_level": "中等风险",
  "credit_score": 642,
  "model_type": "LightGBM",
  "model_auc": 0.8750
}
```

#### 1.2 批量预测

**接口**: `POST /api/predict/batch`

**请求体**:
```json
{
  "applications": [
    { "...": "..." },
    { "...": "..." }
  ]
}
```

**响应**:
```json
{
  "results": [...],
  "total_count": 2,
  "high_risk_count": 0
}
```

#### 1.3 AI风险解释

**接口**: `POST /api/explain/risk`

**描述**: 使用通义千问生成风险分析报告

**请求体**:
```json
{
  "application": {
    "person_age": 35,
    "person_income": 65000,
    "person_home_ownership": "RENT",
    "person_emp_length": 8.0,
    "loan_intent": "DEBTCONSOLIDATION",
    "loan_grade": "B",
    "loan_amnt": 15000,
    "loan_int_rate": 10.5,
    "loan_percent_income": 0.23,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 8
  },
  "prediction_result": {
    "default_probability": 0.2134,
    "risk_level": "中等风险",
    "credit_score": 642,
    "model_type": "LightGBM",
    "model_auc": 0.8750
  }
}
```

**响应**:
```json
{
  "explanation": "## 风险评估报告\n\n### 综合风险评估\n...",
  "generated_by": "通义千问"
}
```

### 2. 分析接口

#### 2.1 模型性能指标

**接口**: `GET /api/analysis/model/metrics`

**描述**: 获取模型性能指标（从元数据动态读取）

**响应**:
```json
{
  "lightgbm_auc": 0.8750,
  "xgboost_auc": 0.8520,
  "scorecard_auc": 0.7630,
  "total_samples": 32581,
  "default_rate": 0.22,
  "n_features": 45
}
```

#### 2.2 特征重要性

**接口**: `GET /api/analysis/features/importance`

**描述**: 获取LightGBM模型特征重要性排名（Top 20）

**响应**:
```json
{
  "features": [
    {"name": "loan_percent_income", "importance": 0.1523, "rank": 1},
    {"name": "loan_grade_ordinal", "importance": 0.1187, "rank": 2},
    {"name": "person_income", "importance": 0.0954, "rank": 3}
  ]
}
```

#### 2.3 风险分布

**接口**: `GET /api/analysis/risk/distribution`

**描述**: 获取训练集风险等级分布

**响应**:
```json
{
  "distribution": {
    "低风险": 8500,
    "中低风险": 7200,
    "中等风险": 6800,
    "高风险": 5500,
    "极高风险": 4581
  },
  "total_count": 32581
}
```

#### 2.4 评分卡分布

**接口**: `GET /api/analysis/scorecard/distribution`

**描述**: 获取信用评分分布统计

**响应**:
```json
{
  "min_score": 300,
  "max_score": 850,
  "mean_score": 612,
  "median_score": 608,
  "score_ranges": {
    "300-500": 3200,
    "500-550": 4100,
    "550-600": 5200,
    "600-650": 6800,
    "650-700": 5500,
    "700-750": 4200,
    "750-850": 3581
  }
}
```

### 3. 历史记录接口

#### 3.1 统计数据

**接口**: `GET /api/history/statistics`

**响应**:
```json
{
  "total": 125,
  "today_count": 18,
  "approved_count": 68,
  "rejected_count": 32,
  "pending_count": 25,
  "avg_amount": 18500.50,
  "high_risk_count": 15
}
```

#### 3.2 小时趋势

**接口**: `GET /api/history/trend/hourly`

**响应**:
```json
{
  "00:00": 2,
  "01:00": 1,
  "...": "...",
  "23:00": 3
}
```

#### 3.3 历史记录列表

**接口**: `GET /api/history/records`

**参数**:
- `limit` (可选): 返回记录数量，默认100
- `start_date` (可选): 开始日期 YYYY-MM-DD
- `end_date` (可选): 结束日期 YYYY-MM-DD
- `risk_level` (可选): 风险等级筛选
- `keyword` (可选): 关键词搜索

#### 3.4 记录详情

**接口**: `GET /api/history/records/{record_id}`

#### 3.5 审核记录

**接口**: `POST /api/history/records/{record_id}/review`

**请求体**:
```json
{
  "status": "已批准",
  "reviewer": "系统管理员",
  "comment": "申请人信用记录良好，收入稳定。"
}
```

## 状态码

- `200` - 请求成功
- `400` - 请求参数错误
- `404` - 记录不存在
- `500` - 服务器内部错误

## 输入字段说明

| 字段 | 类型 | 说明 | 示例 |
|------|------|------|------|
| person_age | int | 年龄 (18-100) | 35 |
| person_income | float | 年收入 | 65000 |
| person_home_ownership | string | 房产状况 | RENT/OWN/MORTGAGE/OTHER |
| person_emp_length | float | 工作年限 (0-60) | 8.0 |
| loan_intent | string | 贷款目的 | DEBTCONSOLIDATION |
| loan_grade | string | 信用等级 | A-G |
| loan_amnt | float | 贷款金额 | 15000 |
| loan_int_rate | float | 利率(%) (0-30) | 10.5 |
| loan_percent_income | float | 贷款占收入比 (0-3) | 0.23 |
| cb_person_default_on_file | string | 历史违约 | Y/N |
| cb_person_cred_hist_length | int | 信用历史年限 (0-60) | 8 |

### 贷款目的选项

| 值 | 中文 |
|----|------|
| DEBTCONSOLIDATION | 债务合并 |
| EDUCATION | 教育 |
| HOMEIMPROVEMENT | 房屋改善 |
| MEDICAL | 医疗 |
| PERSONAL | 个人 |
| VENTURE | 创业 |

### 风险等级

| 等级 | 违约概率范围 |
|------|-------------|
| 低风险 | < 15% |
| 中低风险 | 15% - 25% |
| 中等风险 | 25% - 40% |
| 高风险 | 40% - 55% |
| 极高风险 | > 55% |

## 使用示例

### Python

```python
import requests

response = requests.post(
    'http://localhost:9000/api/predict/default',
    json={
        'person_age': 35,
        'person_income': 65000,
        'person_home_ownership': 'RENT',
        'person_emp_length': 8.0,
        'loan_intent': 'DEBTCONSOLIDATION',
        'loan_grade': 'B',
        'loan_amnt': 15000,
        'loan_int_rate': 10.5,
        'loan_percent_income': 0.23,
        'cb_person_default_on_file': 'N',
        'cb_person_cred_hist_length': 8,
    }
)
result = response.json()
print(f"违约概率: {result['default_probability']:.2%}")
print(f"风险等级: {result['risk_level']}")
print(f"信用评分: {result['credit_score']}")
```

### cURL

```bash
curl -X POST http://localhost:9000/api/predict/default \
  -H "Content-Type: application/json" \
  -d '{"person_age":35,"person_income":65000,"person_home_ownership":"RENT","person_emp_length":8,"loan_intent":"DEBTCONSOLIDATION","loan_grade":"B","loan_amnt":15000,"loan_int_rate":10.5,"loan_percent_income":0.23,"cb_person_default_on_file":"N","cb_person_cred_hist_length":8}'
```

## 注意事项

1. 所有时间戳采用ISO 8601格式
2. 利率输入为百分比（如10.5表示10.5%），后端自动归一化
3. 工作年限若>60自动按月份转换（除以12）
4. AI风险解释功能需要配置有效的DashScope API密钥
5. 历史记录采用内存存储，服务重启后数据清空
6. 信用评分范围为300-850，由WOE评分卡计算
