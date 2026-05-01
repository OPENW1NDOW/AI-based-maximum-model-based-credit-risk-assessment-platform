"""Explanation endpoints."""

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.api.predict import LoanApplication
from backend.llm.qwen_client import qwen_client

router = APIRouter()


class ExplainRequest(BaseModel):
    application: LoanApplication
    prediction_result: Dict[str, Any]


class ExplainResponse(BaseModel):
    explanation: str = Field(..., description="风险分析说明")
    generated_by: str = Field(..., description="生成方式")


class BehaviorAnalysisRequest(BaseModel):
    customer_data: Dict[str, Any]
    transaction_history: Optional[list] = None


class BehaviorAnalysisResponse(BaseModel):
    analysis: str = Field(..., description="行为分析报告")
    generated_by: str = Field(..., description="生成方式")


@router.post("/risk", response_model=ExplainResponse)
async def explain_risk(request: ExplainRequest) -> ExplainResponse:
    """Generate risk explanation for a prediction."""
    try:
        application_payload = _prepare_application_for_report(request.application)
        explanation = qwen_client.generate_risk_explanation(
            application_data=application_payload,
            prediction_result=request.prediction_result,
        )
        generated_by = "通义千问" if qwen_client.api_key else "规则引擎"
        return ExplainResponse(explanation=explanation, generated_by=generated_by)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"解释生成失败: {exc}") from exc


@router.post("/behavior", response_model=BehaviorAnalysisResponse)
async def analyze_behavior(request: BehaviorAnalysisRequest) -> BehaviorAnalysisResponse:
    """Generate customer behavior analysis."""
    try:
        analysis = qwen_client.generate_behavior_analysis(
            customer_data=request.customer_data,
            transaction_history=request.transaction_history,
        )
        generated_by = "通义千问" if qwen_client.api_key else "规则引擎"
        return BehaviorAnalysisResponse(analysis=analysis, generated_by=generated_by)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"行为分析失败: {exc}") from exc


_HOME_CN = {"RENT": "租房", "OWN": "自有住房", "MORTGAGE": "按揭", "OTHER": "其他"}
_INTENT_CN = {
    "DEBTCONSOLIDATION": "债务整合",
    "EDUCATION": "教育",
    "HOMEIMPROVEMENT": "房屋改善",
    "MEDICAL": "医疗",
    "PERSONAL": "个人消费",
    "VENTURE": "创业",
}
_DEFAULT_CN = {"Y": "是", "N": "否"}


def _prepare_application_for_report(application: LoanApplication) -> Dict[str, Any]:
    data = application.model_dump()
    data["person_home_ownership_cn"] = _HOME_CN.get(
        data.get("person_home_ownership", ""), data.get("person_home_ownership", "")
    )
    data["loan_intent_cn"] = _INTENT_CN.get(
        data.get("loan_intent", ""), data.get("loan_intent", "")
    )
    data["cb_person_default_on_file_cn"] = _DEFAULT_CN.get(
        data.get("cb_person_default_on_file", ""), data.get("cb_person_default_on_file", "")
    )
    return data
