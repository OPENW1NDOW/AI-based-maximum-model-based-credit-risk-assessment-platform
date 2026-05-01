"""Load serialized models and metadata from the models directory."""

import pickle
from pathlib import Path
from typing import Any, Dict


class ModelLoader:
    """Singleton-style loader for model artifacts."""

    _instance = None
    _models_loaded = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not ModelLoader._models_loaded:
            self.models_dir = Path(__file__).resolve().parent.parent.parent / "artifacts" / "models"
            self.models: Dict[str, Any] = {}
            self._load_all_models()
            ModelLoader._models_loaded = True

    def _load_model(self, model_name: str) -> Any:
        model_path = self.models_dir / f"{model_name}.pkl"
        if not model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        with open(model_path, "rb") as file:
            return pickle.load(file)

    def _load_all_models(self) -> None:
        print("加载模型文件...")

        self._try_load("xgboost_default", "xgboost_default_model")
        self._try_load("lightgbm_default", "lightgbm_default_model")
        self._try_load("model_metadata", "model_metadata", default={})
        self._try_load("calibration_params", "calibration_params", default={})
        self._try_load("scorecard", "scorecard_model")
        self._try_load("woe_mapping", "scorecard_woe_mapping", default={})
        self._try_load(
            "scorecard_params",
            "scorecard_params",
            default={"base_score": 600, "base_odds": 20, "pdo": 50},
        )
        self._try_load("scorecard_feature_names", "scorecard_feature_names", default=[])
        self._try_load("scaler", "scaler")
        self._try_load("label_encoders", "label_encoders", default={})
        self._try_load("feature_names", "feature_names", default=[])
        self._try_load("fill_params", "fill_params", default={})
        self._try_load("risk_distribution", "risk_distribution", default={})

        print(f"已加载 {len(self.models)} 个模型/组件")

    def _try_load(self, key: str, artifact_name: str, default: Any = None) -> None:
        try:
            self.models[key] = self._load_model(artifact_name)
        except Exception as exc:
            print(f"加载 {artifact_name} 失败: {exc}")
            if default is not None:
                self.models[key] = default

    def get_model(self, model_name: str) -> Any:
        if model_name not in self.models:
            raise ValueError(f"模型不存在: {model_name}")
        return self.models[model_name]

    def get_all_models(self) -> Dict[str, Any]:
        return self.models


model_loader = ModelLoader()
