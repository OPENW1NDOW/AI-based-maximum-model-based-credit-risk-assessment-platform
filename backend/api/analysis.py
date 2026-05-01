"""Analysis and reporting endpoints."""

from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.api.predict import HIGH_RISK, LOW_RISK, MEDIUM_LOW_RISK, MEDIUM_RISK, VERY_HIGH_RISK
from backend.models.model_loader import model_loader

router = APIRouter()


class ModelMetricsResponse(BaseModel):
    lightgbm_auc: float
    xgboost_auc: float
    scorecard_auc: float
    total_samples: int
    default_rate: float
    n_features: int


class FeatureImportanceResponse(BaseModel):
    features: List[Dict[str, Any]]


class RiskDistributionResponse(BaseModel):
    distribution: Dict[str, int]
    total_count: int


@router.get("/model/metrics", response_model=ModelMetricsResponse)
async def get_model_metrics() -> ModelMetricsResponse:
    """Return model metrics loaded from serialized metadata."""
    try:
        metadata = model_loader.get_model("model_metadata")
        scorecard_params = model_loader.get_model("scorecard_params")
        scorecard_auc = scorecard_params.get("distribution_stats", {}).get("auc", 0.0)

        return ModelMetricsResponse(
            lightgbm_auc=metadata.get("lightgbm_auc", 0.0),
            xgboost_auc=metadata.get("xgboost_auc", 0.0),
            scorecard_auc=scorecard_auc,
            total_samples=metadata.get("train_samples", 0) + metadata.get("test_samples", 0),
            default_rate=metadata.get("default_rate_train", 0.0),
            n_features=metadata.get("n_features", 0),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"获取指标失败: {exc}") from exc


@router.get("/features/importance", response_model=FeatureImportanceResponse)
async def get_feature_importance() -> FeatureImportanceResponse:
    """Return top feature importances from the primary model."""
    try:
        lgb_model = model_loader.get_model("lightgbm_default")
        feature_names = model_loader.get_model("feature_names")

        importance = lgb_model.feature_importances_
        features = [
            {"name": name, "importance": float(score), "rank": rank + 1}
            for rank, (name, score) in enumerate(
                sorted(zip(feature_names, importance), key=lambda item: item[1], reverse=True)[:20]
            )
        ]
        return FeatureImportanceResponse(features=features)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"获取特征重要性失败: {exc}") from exc


@router.get("/risk/distribution", response_model=RiskDistributionResponse)
async def get_risk_distribution() -> RiskDistributionResponse:
    """Return training-set risk distribution."""
    try:
        risk_dist = model_loader.get_model("risk_distribution")
        return RiskDistributionResponse(
            distribution=risk_dist.get("distribution", {}),
            total_count=risk_dist.get("total_count", 0),
        )
    except Exception:
        return RiskDistributionResponse(
            distribution={
                LOW_RISK: 0,
                MEDIUM_LOW_RISK: 0,
                MEDIUM_RISK: 0,
                HIGH_RISK: 0,
                VERY_HIGH_RISK: 0,
            },
            total_count=0,
        )


@router.get("/scorecard/distribution")
async def get_scorecard_distribution() -> Dict[str, Any]:
    """Return credit score distribution stats."""
    try:
        params = model_loader.get_model("scorecard_params")
        stats = params.get("distribution_stats", {})
        return {
            "min_score": stats.get("min_score", 300),
            "max_score": stats.get("max_score", 850),
            "mean_score": stats.get("mean_score", 600),
            "median_score": stats.get("median_score", 600),
            "score_ranges": stats.get("score_ranges", {}),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"获取评分分布失败: {exc}") from exc


@router.post("/portfolio/risk")
async def analyze_portfolio_risk(applications: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a simple portfolio-level summary."""
    try:
        if not applications:
            return {
                "total_applications": 0,
                "total_loan_amount": 0,
                "average_loan_amount": 0,
                "recommendation": "无申请数据",
            }

        total_amount = sum(float(app.get("loan_amnt", 0) or 0) for app in applications)
        return {
            "total_applications": len(applications),
            "total_loan_amount": total_amount,
            "average_loan_amount": total_amount / len(applications),
            "recommendation": "建议控制高风险贷款占比，并结合单笔预测结果复核",
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"组合风险分析失败: {exc}") from exc
