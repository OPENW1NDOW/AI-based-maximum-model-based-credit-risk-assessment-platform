"""In-memory prediction history store."""

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, List, Optional

APPROVED = "已批准"
REJECTED = "已拒绝"
PENDING = "待审核"
HIGH_RISK_LEVELS = {"高风险", "极高风险"}


@dataclass
class PredictionRecord:
    id: str
    timestamp: str
    application: Dict
    prediction_result: Dict
    risk_level: str
    credit_score: int
    default_probability: float
    model_type: str = "LightGBM"
    review_status: str = PENDING
    review_time: Optional[str] = None
    reviewer: Optional[str] = None
    review_comment: Optional[str] = None


class HistoryStore:
    """Simple singleton-like in-memory record store."""

    _instance = None
    _initialized = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not self._initialized:
            self.records: List[PredictionRecord] = []
            self._initialized = True

    def add_record(self, record: PredictionRecord) -> None:
        self.records.append(record)
        if len(self.records) > 1000:
            self.records = self.records[-1000:]

    def get_recent_records(self, limit: int = 50) -> List[Dict]:
        records = sorted(self.records, key=lambda item: item.timestamp, reverse=True)
        return [asdict(record) for record in records[:limit]]

    def get_record_by_id(self, record_id: str) -> Optional[Dict]:
        for record in self.records:
            if record.id == record_id:
                return asdict(record)
        return None

    def get_statistics(self) -> Dict:
        if not self.records:
            return {
                "total": 0,
                "today_count": 0,
                "approved_count": 0,
                "rejected_count": 0,
                "pending_count": 0,
                "avg_amount": 0.0,
                "high_risk_count": 0,
            }

        today = datetime.now().date()
        today_records = [r for r in self.records if datetime.fromisoformat(r.timestamp).date() == today]
        approved = sum(1 for r in self.records if r.review_status == APPROVED)
        rejected = sum(1 for r in self.records if r.review_status == REJECTED)
        pending = sum(1 for r in self.records if r.review_status == PENDING)
        high_risk = sum(1 for r in self.records if r.risk_level in HIGH_RISK_LEVELS)
        amounts = [float(r.application.get("loan_amnt", 0) or 0) for r in self.records]

        return {
            "total": len(self.records),
            "today_count": len(today_records),
            "approved_count": approved,
            "rejected_count": rejected,
            "pending_count": pending,
            "avg_amount": sum(amounts) / len(amounts) if amounts else 0.0,
            "high_risk_count": high_risk,
        }

    def get_hourly_trend(self) -> Dict[str, int]:
        today = datetime.now().date()
        today_records = [r for r in self.records if datetime.fromisoformat(r.timestamp).date() == today]
        hourly_count = {f"{hour:02d}:00": 0 for hour in range(24)}
        for record in today_records:
            hourly_count[f"{datetime.fromisoformat(record.timestamp).hour:02d}:00"] += 1
        return hourly_count

    def search_records(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        risk_level: Optional[str] = None,
        keyword: Optional[str] = None,
    ) -> List[Dict]:
        filtered: List[PredictionRecord] = self.records

        if start_date:
            start = datetime.fromisoformat(start_date)
            filtered = [r for r in filtered if datetime.fromisoformat(r.timestamp) >= start]
        if end_date:
            end = datetime.fromisoformat(end_date)
            filtered = [r for r in filtered if datetime.fromisoformat(r.timestamp) <= end]
        if risk_level and risk_level != "全部":
            filtered = [r for r in filtered if r.risk_level == risk_level]
        if keyword:
            lowered = keyword.lower()
            filtered = [r for r in filtered if lowered in r.id.lower()]

        filtered = sorted(filtered, key=lambda item: item.timestamp, reverse=True)
        return [asdict(record) for record in filtered]

    def update_review_status(
        self,
        record_id: str,
        status: str,
        reviewer: str = "系统管理员",
        comment: Optional[str] = None,
    ) -> bool:
        for record in self.records:
            if record.id == record_id:
                record.review_status = status
                record.review_time = datetime.now().isoformat()
                record.reviewer = reviewer
                record.review_comment = comment
                return True
        return False


history_store = HistoryStore()
