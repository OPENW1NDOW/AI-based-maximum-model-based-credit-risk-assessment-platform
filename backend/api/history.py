"""History and review endpoints."""

from typing import Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from backend.models.history_store import history_store

router = APIRouter()

APPROVED = "已批准"
REJECTED = "已拒绝"
PENDING = "待审核"


class StatisticsResponse(BaseModel):
    total: int
    today_count: int
    approved_count: int
    rejected_count: int
    pending_count: int
    avg_amount: float
    high_risk_count: int


class HourlyTrendResponse(BaseModel):
    hours: List[str]
    counts: List[int]


class ReviewRequest(BaseModel):
    status: str
    reviewer: str = "系统管理员"
    comment: Optional[str] = None


@router.get("/statistics", response_model=StatisticsResponse)
async def get_statistics() -> StatisticsResponse:
    return StatisticsResponse(**history_store.get_statistics())


@router.get("/trend/hourly", response_model=HourlyTrendResponse)
async def get_hourly_trend() -> HourlyTrendResponse:
    trend = history_store.get_hourly_trend()
    return HourlyTrendResponse(hours=list(trend.keys()), counts=list(trend.values()))


@router.get("/records", response_model=List[Dict])
async def get_records(
    limit: int = Query(50, ge=1, le=100, description="返回记录数"),
    start_date: Optional[str] = Query(None, description="开始日期 ISO 格式"),
    end_date: Optional[str] = Query(None, description="结束日期 ISO 格式"),
    risk_level: Optional[str] = Query(None, description="风险等级"),
    keyword: Optional[str] = Query(None, description="搜索关键字"),
) -> List[Dict]:
    if any([start_date, end_date, risk_level, keyword]):
        records = history_store.search_records(
            start_date=start_date,
            end_date=end_date,
            risk_level=risk_level,
            keyword=keyword,
        )
        return records[:limit]
    return history_store.get_recent_records(limit=limit)


@router.get("/records/{record_id}", response_model=Dict)
async def get_record_detail(record_id: str) -> Dict:
    record = history_store.get_record_by_id(record_id)
    if not record:
        raise HTTPException(status_code=404, detail="记录不存在")
    return record


@router.post("/records/{record_id}/review")
async def review_record(record_id: str, request: ReviewRequest) -> Dict[str, object]:
    if request.status not in [APPROVED, REJECTED]:
        raise HTTPException(status_code=400, detail="审核状态必须是'已批准'或'已拒绝'")

    success = history_store.update_review_status(
        record_id=record_id,
        status=request.status,
        reviewer=request.reviewer,
        comment=request.comment,
    )
    if not success:
        raise HTTPException(status_code=404, detail="记录不存在")

    return {
        "success": True,
        "message": f"审核完成：{request.status}",
        "record_id": record_id,
        "status": request.status,
        "reviewer": request.reviewer,
    }
