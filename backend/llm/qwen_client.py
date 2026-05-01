"""DashScope Qwen client with fallback text generation."""

import os
from typing import Any, Dict, Optional

from dotenv import load_dotenv

load_dotenv()

try:
    from dashscope import Generation

    DASHSCOPE_AVAILABLE = True
except ImportError:
    DASHSCOPE_AVAILABLE = False
    print("警告: dashscope 未安装，LLM 功能不可用")


class QwenClient:
    """Thin wrapper around DashScope Generation API."""

    def __init__(self):
        self.api_key = os.getenv("DASHSCOPE_API_KEY")
        if not self.api_key and DASHSCOPE_AVAILABLE:
            print("警告: DASHSCOPE_API_KEY 未设置")
        self.model = os.getenv("MODEL_NAME", "qwen3.6-flash")

    def generate_risk_explanation(
        self,
        application_data: Dict[str, Any],
        prediction_result: Dict[str, Any],
    ) -> str:
        if not DASHSCOPE_AVAILABLE or not self.api_key:
            return self._generate_fallback_explanation(application_data, prediction_result)

        prompt = self._build_risk_analysis_prompt(application_data, prediction_result)
        try:
            response = Generation.call(
                model=self.model,
                prompt=prompt,
                api_key=self.api_key,
                temperature=0.7,
                max_tokens=1500,
            )
            if response.status_code == 200:
                return response.output.text
            print(f"LLM 调用失败: {response.message}")
        except Exception as exc:
            print(f"LLM 生成异常: {exc}")

        return self._generate_fallback_explanation(application_data, prediction_result)

    def _build_risk_analysis_prompt(
        self,
        application_data: Dict[str, Any],
        prediction_result: Dict[str, Any],
    ) -> str:
        return f"""你是一位资深的银行信贷风险分析专家，请根据以下信息提供简洁、专业的风险评估报告。

申请人信息:
- 年龄: {application_data.get('person_age', 'N/A')}
- 年收入: {application_data.get('person_income', 0)}
- 住房情况: {application_data.get('person_home_ownership_cn', application_data.get('person_home_ownership', 'N/A'))}
- 工作年限: {application_data.get('person_emp_length', 0)}
- 信用历史年限: {application_data.get('cb_person_cred_hist_length', 0)}
- 历史违约记录: {application_data.get('cb_person_default_on_file_cn', application_data.get('cb_person_default_on_file', 'N/A'))}

贷款信息:
- 金额: {application_data.get('loan_amnt', 0)}
- 用途: {application_data.get('loan_intent_cn', application_data.get('loan_intent', 'N/A'))}
- 信用等级: {application_data.get('loan_grade', 'N/A')}
- 利率: {application_data.get('loan_int_rate', 0)}
- 贷款收入比: {application_data.get('loan_percent_income', 0)}

模型结果:
- 违约概率: {prediction_result.get('default_probability', 0):.2%}
- 风险等级: {prediction_result.get('risk_level', 'N/A')}
- 信用评分: {prediction_result.get('credit_score', 0)}
- 模型类型: {prediction_result.get('model_type', 'N/A')}
- 模型 AUC: {prediction_result.get('model_auc', 0):.4f}

请按以下结构输出:
1. 综合风险评估
2. 关键风险因素
3. 有利因素
4. 审批建议
5. 风险缓释措施

控制在 500 字内。"""

    def _generate_fallback_explanation(
        self,
        application_data: Dict[str, Any],
        prediction_result: Dict[str, Any],
    ) -> str:
        default_prob = float(prediction_result.get("default_probability", 0) or 0)
        risk_level = prediction_result.get("risk_level") or "未知"
        credit_score = prediction_result.get("credit_score", 0)

        income = application_data.get("person_income", 0)
        age = application_data.get("person_age", 0)
        emp_length = application_data.get("person_emp_length", 0)
        cred_hist = application_data.get("cb_person_cred_hist_length", 0)
        default_on_file = application_data.get("cb_person_default_on_file", "N")
        loan_grade = application_data.get("loan_grade", "N/A")
        loan_percent_income = application_data.get("loan_percent_income", 0)

        positives = []
        if income >= 80000:
            positives.append("收入水平较高，还款能力较强")
        if emp_length >= 5:
            positives.append(f"工作年限 {emp_length} 年，就业稳定性较好")
        if default_on_file == "N":
            positives.append("无历史违约记录")
        if cred_hist >= 5:
            positives.append(f"信用历史 {cred_hist} 年，信用积累较充分")
        if loan_percent_income <= 0.20:
            positives.append("贷款收入比较低，还款压力可控")
        if loan_grade in {"A", "B", "C"}:
            positives.append(f"信用等级 {loan_grade}，资质较好")
        if 30 <= age <= 50:
            positives.append("年龄处于相对稳定阶段")

        watch_points = []
        if default_prob > 0.40:
            watch_points.append("违约概率偏高")
        if default_on_file == "Y":
            watch_points.append("存在历史违约记录")
        if loan_percent_income > 0.40:
            watch_points.append("贷款收入比过高，还款压力较大")
        if emp_length < 2:
            watch_points.append("工作年限较短，收入稳定性待验证")
        if cred_hist < 3:
            watch_points.append("信用历史较短，评估信息有限")
        if age < 25:
            watch_points.append("申请人年龄较小，信用积累有限")
        if loan_grade in {"F", "G"}:
            watch_points.append(f"信用等级 {loan_grade}，风险偏高")

        if default_prob <= 0.15:
            decision = "建议批准"
            decision_desc = "整体风险较低，可按标准流程审批"
        elif default_prob <= 0.25:
            decision = "谨慎批准"
            decision_desc = "建议补充核验收入与稳定性信息"
        elif default_prob <= 0.40:
            decision = "进一步审核"
            decision_desc = "风险处于中间区间，建议人工复核"
        else:
            decision = "建议拒绝"
            decision_desc = "违约风险较高，不建议直接批准"

        mitigation = (
            "建议降低授信额度、补充收入证明，并增加人工复核。"
            if decision != "建议批准"
            else "可按标准贷后管理策略执行。"
        )

        positives_text = "\n".join(f"- {item}" for item in positives) if positives else "- 暂无明显优势"
        watch_points_text = (
            "\n".join(f"- {item}" for item in watch_points) if watch_points else "- 暂未发现突出风险"
        )

        return f"""## 风险评估报告

### 核心结果
- 违约概率: {default_prob:.2%}
- 风险等级: {risk_level}
- 信用评分: {credit_score}

### 有利因素
{positives_text}

### 风险提示
{watch_points_text}

### 审批建议
**{decision}** - {decision_desc}

### 风险缓释措施
{mitigation}
"""

    def generate_behavior_analysis(
        self,
        customer_data: Dict[str, Any],
        transaction_history: Optional[list] = None,
    ) -> str:
        if not DASHSCOPE_AVAILABLE or not self.api_key:
            return "行为分析功能需要配置通义千问 API Key"

        prompt = f"""作为数据分析专家，请根据以下客户信息生成行为分析摘要。

客户画像:
- 年龄: {customer_data.get('person_age', 'N/A')}
- 收入: {customer_data.get('person_income', 0)}
- 贷款用途: {customer_data.get('loan_intent', 'N/A')}
- 信用等级: {customer_data.get('loan_grade', 'N/A')}
- 工作年限: {customer_data.get('person_emp_length', 0)}
- 信用历史: {customer_data.get('cb_person_cred_hist_length', 0)}

请输出:
1. 客户特征分析
2. 潜在需求识别
3. 产品建议

控制在 300 字内。"""

        try:
            response = Generation.call(
                model=self.model,
                prompt=prompt,
                api_key=self.api_key,
                temperature=0.7,
                max_tokens=800,
            )
            if response.status_code == 200:
                return response.output.text
            return "行为分析生成失败"
        except Exception as exc:
            print(f"行为分析异常: {exc}")
            return "行为分析暂时不可用"


qwen_client = QwenClient()
