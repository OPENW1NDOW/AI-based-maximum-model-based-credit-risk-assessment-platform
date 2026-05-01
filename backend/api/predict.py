"""Prediction API endpoints."""

from datetime import datetime
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.models.feature_processor import feature_processor
from backend.models.history_store import PredictionRecord, history_store
from backend.models.model_loader import model_loader

router = APIRouter()

LOW_RISK = "低风险"
MEDIUM_LOW_RISK = "中低风险"
MEDIUM_RISK = "中等风险"
HIGH_RISK = "高风险"
VERY_HIGH_RISK = "极高风险"
HIGH_RISK_LEVELS = {HIGH_RISK, VERY_HIGH_RISK}


class LoanApplication(BaseModel):
    """Loan application payload for the credit risk model."""

    person_age: int = Field(..., ge=18, le=100, description="年龄", examples=[35])
    person_income: float = Field(..., ge=0, description="年收入", examples=[65000])
    person_home_ownership: str = Field(
        ..., description="住房情况: RENT/OWN/MORTGAGE/OTHER", examples=["RENT"]
    )
    person_emp_length: float = Field(
        ..., ge=0, le=60, description="工作年限", examples=[8.0]
    )
    loan_intent: str = Field(..., description="贷款用途", examples=["DEBTCONSOLIDATION"])
    loan_grade: str = Field(..., description="信用等级 A-G", examples=["B"])
    loan_amnt: float = Field(..., ge=0, description="贷款金额", examples=[15000])
    loan_int_rate: float = Field(..., ge=0, le=30, description="利率(%)", examples=[10.5])
    loan_percent_income: float = Field(
        ..., ge=0, le=3, description="贷款收入比", examples=[0.23]
    )
    cb_person_default_on_file: str = Field(
        ..., description="历史违约记录 Y/N", examples=["N"]
    )
    cb_person_cred_hist_length: int = Field(
        ..., ge=0, le=60, description="信用历史年限", examples=[8]
    )


class DefaultPredictionResponse(BaseModel):
    default_probability: float = Field(..., description="违约概率 0-1")
    risk_level: str = Field(..., description="风险等级")
    credit_score: int = Field(..., description="信用评分 300-850")
    model_type: str = Field(..., description="使用的模型")
    model_auc: float = Field(..., description="当前模型 AUC")


class BatchPredictionRequest(BaseModel):
    applications: List[LoanApplication]


class BatchPredictionResponse(BaseModel):
    results: List[Dict[str, Any]]
    total_count: int
    high_risk_count: int


@router.post("/default", response_model=DefaultPredictionResponse)
async def predict_default(application: LoanApplication) -> DefaultPredictionResponse:
    """Run default prediction and score generation."""
    try:
        features = feature_processor.process_input(application.model_dump())

        model_type = "LightGBM"
        lgb_model = model_loader.get_model("lightgbm_default")
        if lgb_model is not None:
            raw_prob = lgb_model.predict_proba(features)[0][1]
        else:
            xgb_model = model_loader.get_model("xgboost_default")
            if xgb_model is None:
                raise HTTPException(status_code=500, detail="没有可用的预测模型")
            raw_prob = xgb_model.predict_proba(features)[0][1]
            model_type = "XGBoost"

        cal_params = model_loader.get_model("calibration_params")
        default_prob = calibrate_probability(raw_prob, cal_params.get(model_type.lower(), {}))

        credit_score = compute_credit_score(application)
        risk_level = assess_risk_level(default_prob)

        metadata = model_loader.get_model("model_metadata")
        model_auc = metadata.get(f"{model_type.lower()}_auc", 0.0)

        record_id = f"APP{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
        history_store.add_record(
            PredictionRecord(
                id=record_id,
                timestamp=datetime.now().isoformat(),
                application=application.model_dump(),
                prediction_result={
                    "default_probability": float(default_prob),
                    "credit_score": int(credit_score),
                    "risk_level": risk_level,
                    "model_type": model_type,
                },
                risk_level=risk_level,
                credit_score=int(credit_score),
                default_probability=float(default_prob),
                model_type=model_type,
            )
        )

        return DefaultPredictionResponse(
            default_probability=float(default_prob),
            risk_level=risk_level,
            credit_score=int(credit_score),
            model_type=model_type,
            model_auc=float(model_auc),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"预测失败: {exc}") from exc


@router.post("/fraud")
async def detect_fraud() -> Dict[str, Any]:
    """Legacy endpoint retained for compatibility."""
    return {
        "is_fraud": False,
        "fraud_score": 0.0,
        "note": "欺诈检测已合并到违约预测模型，请使用 /api/predict/default",
    }


@router.post("/batch", response_model=BatchPredictionResponse)
async def batch_predict(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Run prediction for multiple applications."""
    try:
        results: List[Dict[str, Any]] = []
        high_risk_count = 0

        for application in request.applications:
            result = await predict_default(application)
            result_dict = result.model_dump()
            result_dict["application"] = application.model_dump()
            results.append(result_dict)
            if result.risk_level in HIGH_RISK_LEVELS:
                high_risk_count += 1

        return BatchPredictionResponse(
            results=results,
            total_count=len(results),
            high_risk_count=high_risk_count,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"批量预测失败: {exc}") from exc


@router.get("/score/{application_id}")
async def get_credit_score_detail(application_id: str) -> Dict[str, Any]:
    """Get score details from a stored prediction record."""
    record = history_store.get_record_by_id(application_id)
    if not record:
        raise HTTPException(status_code=404, detail="记录不存在")

    return {
        "credit_score": record.get("credit_score"),
        "risk_level": record.get("risk_level"),
        "default_probability": record.get("default_probability"),
    }


def compute_credit_score(application: LoanApplication) -> float:
    """Compute scorecard-based credit score."""
    scorecard_model = model_loader.get_model("scorecard")
    woe_mapping = model_loader.get_model("woe_mapping")
    scorecard_params = model_loader.get_model("scorecard_params")
    scorecard_features = model_loader.get_model("scorecard_feature_names")

    df = feature_processor.process_input(application.model_dump())
    x_woe = pd.DataFrame(index=df.index)

    for feature in scorecard_features:
        if feature not in df.columns:
            x_woe[feature] = 0.0
            continue

        if feature not in woe_mapping:
            x_woe[feature] = df[feature]
            continue

        try:
            woe_keys = list(woe_mapping[feature].keys())
            right_edges = [interval.right for interval in woe_keys]
            left_edge = woe_keys[0].left
            bins = [left_edge] + right_edges
            binned = pd.cut(df[feature], bins=bins, include_lowest=True, duplicates="drop")
            x_woe[feature] = binned.map(woe_mapping[feature]).fillna(0.0)
        except Exception:
            x_woe[feature] = 0.0

    x_woe = x_woe.reindex(columns=scorecard_features, fill_value=0.0)
    log_odds = scorecard_model.decision_function(x_woe)
    factor = scorecard_params["factor"]
    base_score_calc = scorecard_params["base_score_calc"]
    score = base_score_calc - factor * log_odds[0]

    return min(max(float(score), 300.0), 850.0)


def calibrate_probability(raw_prob: float, cal_params: Dict[str, Any]) -> float:
    """Apply temperature scaling / Platt-style calibration."""
    if not cal_params:
        return float(raw_prob)

    base_rate = float(cal_params.get("base_rate", 0.22))
    temperature = float(cal_params.get("temperature", 1.0))
    raw_prob = float(np.clip(raw_prob, 1e-6, 1 - 1e-6))
    logit = np.log(raw_prob / (1 - raw_prob))
    base_logit = np.log(base_rate / (1 - base_rate))
    calibrated_logit = base_logit + (logit - base_logit) / temperature

    return float(np.clip(1 / (1 + np.exp(-calibrated_logit)), 1e-6, 1 - 1e-6))


def assess_risk_level(default_prob: float) -> str:
    """Map probability to business-facing risk labels."""
    if default_prob < 0.15:
        return LOW_RISK
    if default_prob < 0.25:
        return MEDIUM_LOW_RISK
    if default_prob < 0.40:
        return MEDIUM_RISK
    if default_prob < 0.55:
        return HIGH_RISK
    return VERY_HIGH_RISK
