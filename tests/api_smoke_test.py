"""Manual API smoke test script."""

import json

import requests

BASE_URL = "http://localhost:9000"


def test_health():
    print("测试健康检查...")
    response = requests.get(f"{BASE_URL}/health", timeout=10)
    print(f"状态码: {response.status_code}")
    print(f"响应: {response.json()}\n")


def test_predict_default():
    print("测试默认预测...")
    data = {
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
        "cb_person_cred_hist_length": 8,
    }
    response = requests.post(f"{BASE_URL}/api/predict/default", json=data, timeout=20)
    print(f"状态码: {response.status_code}")
    print(f"响应: {json.dumps(response.json(), indent=2, ensure_ascii=False)}\n")
    return response.json()


def test_predict_high_risk():
    print("测试高风险样本...")
    data = {
        "person_age": 22,
        "person_income": 28000,
        "person_home_ownership": "RENT",
        "person_emp_length": 1.0,
        "loan_intent": "PERSONAL",
        "loan_grade": "F",
        "loan_amnt": 25000,
        "loan_int_rate": 20.0,
        "loan_percent_income": 0.89,
        "cb_person_default_on_file": "Y",
        "cb_person_cred_hist_length": 2,
    }
    response = requests.post(f"{BASE_URL}/api/predict/default", json=data, timeout=20)
    print(f"状态码: {response.status_code}")
    print(f"响应: {json.dumps(response.json(), indent=2, ensure_ascii=False)}\n")
    return response.json()


def test_explain_risk():
    print("测试风险解释...")
    data = {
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
            "cb_person_cred_hist_length": 8,
        },
        "prediction_result": {
            "default_probability": 0.22,
            "risk_level": "中等风险",
            "credit_score": 620,
            "model_type": "LightGBM",
            "model_auc": 0.8750,
        },
    }
    response = requests.post(f"{BASE_URL}/api/explain/risk", json=data, timeout=30)
    print(f"状态码: {response.status_code}")
    result = response.json()
    print(f"生成方式: {result['generated_by']}")
    print(f"解释内容:\n{result['explanation']}\n")


def test_model_metrics():
    print("测试模型指标...")
    response = requests.get(f"{BASE_URL}/api/analysis/model/metrics", timeout=10)
    print(f"状态码: {response.status_code}")
    print(f"响应: {json.dumps(response.json(), indent=2, ensure_ascii=False)}\n")


def test_feature_importance():
    print("测试特征重要性...")
    response = requests.get(f"{BASE_URL}/api/analysis/features/importance", timeout=10)
    print(f"状态码: {response.status_code}")
    result = response.json()
    print("Top 10 特征:")
    for feature in result["features"][:10]:
        print(f"  {feature['rank']}. {feature['name']}: {feature['importance']:.4f}")
    print()


def test_risk_distribution():
    print("测试风险分布...")
    response = requests.get(f"{BASE_URL}/api/analysis/risk/distribution", timeout=10)
    print(f"状态码: {response.status_code}")
    print(f"响应: {json.dumps(response.json(), indent=2, ensure_ascii=False)}\n")


if __name__ == "__main__":
    print("=" * 60)
    print("银行信贷风险评估平台 API 测试")
    print("=" * 60 + "\n")
    try:
        test_health()
        test_predict_default()
        test_predict_high_risk()
        test_explain_risk()
        test_model_metrics()
        test_feature_importance()
        test_risk_distribution()
        print("=" * 60)
        print("所有测试完成")
        print("=" * 60)
    except requests.exceptions.ConnectionError:
        print("错误: 无法连接到后端服务")
        print("请先运行: python run_backend.py")
    except Exception as exc:
        print(f"测试失败: {exc}")
