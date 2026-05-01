"""
特征处理器
将 11 字段 API 输入转换为模型就绪的特征向量，逻辑与训练脚本完全一致
"""

import pandas as pd
import numpy as np
from typing import Dict, Any


class FeatureProcessor:
    """特征处理器：API输入 → 衍生特征 → 编码 → 对齐 → 标准化"""

    def __init__(self, scaler, label_encoders, feature_names, fill_params):
        self.scaler = scaler
        self.label_encoders = label_encoders
        self.feature_names = feature_names
        self.fill_params = fill_params

    def process_input(self, data: Dict[str, Any]) -> pd.DataFrame:
        """
        完整特征工程管线
        返回: pd.DataFrame, 1行 x N列, 已标准化
        """
        data = self._normalize_inputs(data)
        mapped = self._map_to_internal(data)
        df = pd.DataFrame([mapped])

        df = self._create_basic_features(df)
        df = self._create_interaction_features(df)
        df = self._encode_categorical_features(df)
        X = self._align_features(df)

        X_scaled = self.scaler.transform(X)
        return pd.DataFrame(X_scaled, columns=self.feature_names, index=X.index)

    def _normalize_inputs(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """输入值校验和归一化"""
        normalized = data.copy()

        # loan_int_rate: 百分比 → 小数
        int_rate = normalized.get('loan_int_rate')
        try:
            if int_rate is not None:
                int_rate = float(int_rate)
                if int_rate > 1:
                    int_rate /= 100.0
                normalized['loan_int_rate'] = round(max(int_rate, 0.0), 6)
        except (TypeError, ValueError):
            normalized['loan_int_rate'] = 0.0

        # person_emp_length: 单位转换
        emp = normalized.get('person_emp_length')
        try:
            if emp is not None:
                emp = float(emp)
                if emp > 60:
                    emp = emp / 12.0
                normalized['person_emp_length'] = emp
        except (TypeError, ValueError):
            normalized['person_emp_length'] = 0.0

        return normalized

    def _map_to_internal(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """API字段 → 内部列名"""
        return {
            'person_age': data.get('person_age', 35),
            'person_income': data.get('person_income', 50000),
            'person_home_ownership': data.get('person_home_ownership', 'RENT'),
            'person_emp_length': data.get('person_emp_length', 5.0),
            'loan_intent': data.get('loan_intent', 'DEBTCONSOLIDATION'),
            'loan_grade': data.get('loan_grade', 'C'),
            'loan_amnt': data.get('loan_amnt', 10000),
            'loan_int_rate': data.get('loan_int_rate', 0.10),
            'loan_percent_income': data.get('loan_percent_income', 0.20),
            'cb_person_default_on_file': data.get('cb_person_default_on_file', 'N'),
            'cb_person_cred_hist_length': data.get('cb_person_cred_hist_length', 5),
        }

    def _create_basic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        df['monthly_income'] = df['person_income'] / 12
        df['income_to_age_ratio'] = df['person_income'] / (df['person_age'] + 1)
        df['loan_to_income_ratio'] = np.where(
            df['person_income'] > 0,
            df['loan_amnt'] / df['person_income'],
            0
        )
        df['loan_grade_ordinal'] = df['loan_grade'].map({
            'A': 7, 'B': 6, 'C': 5, 'D': 4, 'E': 3, 'F': 2, 'G': 1
        }).fillna(5).astype(int)

        df['default_history_flag'] = (df['cb_person_default_on_file'] == 'Y').astype(int)
        df['home_ownership_risk'] = df['person_home_ownership'].map({
            'OWN': 1, 'MORTGAGE': 2, 'RENT': 3, 'OTHER': 4
        }).fillna(4).astype(int)

        df['cred_hist_to_age_ratio'] = df['cb_person_cred_hist_length'] / (df['person_age'] + 1)
        df['income_per_year_of_emp'] = np.where(
            df['person_emp_length'] > 0,
            df['person_income'] / (df['person_emp_length'] + 1),
            df['person_income']
        )
        # 估算月供 (36期等额本息)
        r = df['loan_int_rate'] / 12
        n = 36
        eps = 1e-10
        df['estimated_monthly_payment'] = df['loan_amnt'] * r * (1 + r) ** n / ((1 + r) ** n - 1 + eps)
        df['payment_to_income_ratio'] = np.where(
            df['monthly_income'] > 0,
            df['estimated_monthly_payment'] / df['monthly_income'],
            0
        )

        # 年龄分段
        age_bins = [0, 25, 35, 50, 150]
        age_labels = ['young', 'adult', 'middle', 'senior']
        df['age_group'] = pd.cut(df['person_age'], bins=age_bins, labels=age_labels)

        # 收入分段（使用训练时的分位数逻辑，推理时根据实际值分配）
        income = df['person_income'].iloc[0]
        if income < 35000:
            df['income_level'] = 'low'
        elif income < 55000:
            df['income_level'] = 'med_low'
        elif income < 80000:
            df['income_level'] = 'med_high'
        else:
            df['income_level'] = 'high'
        df['income_level'] = pd.Categorical([df['income_level'].iloc[0]] if isinstance(df['income_level'], pd.Series) else [df['income_level']],
                                            categories=['low', 'med_low', 'med_high', 'high'])

        # 贷款收入比分段
        lir = df['loan_to_income_ratio'].iloc[0]
        if lir <= 0.15:
            li_label = 'very_low'
        elif lir <= 0.25:
            li_label = 'low'
        elif lir <= 0.40:
            li_label = 'medium'
        else:
            li_label = 'high'
        df['lir_level'] = pd.Categorical([li_label], categories=['very_low', 'low', 'medium', 'high'])

        return df

    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        df['age_credit_interaction'] = df['person_age'] * df['cb_person_cred_hist_length']
        df['income_loan_interaction'] = df['person_income'] * df['loan_percent_income']
        df['grade_rate_interaction'] = df['loan_grade_ordinal'] * df['loan_int_rate']
        df['default_income_interaction'] = df['default_history_flag'] * df['person_income']
        df['emp_home_interaction'] = df['person_emp_length'] * df['home_ownership_risk']
        df['age_emp_interaction'] = df['person_age'] * df['person_emp_length']
        df['grade_income_interaction'] = df['loan_grade_ordinal'] * np.log1p(df['person_income'])

        return df

    def _encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # One-Hot: person_home_ownership
        for htype in ['MORTGAGE', 'OTHER', 'RENT']:
            col = f'home_{htype}'
            df[col] = 1 if df['person_home_ownership'].iloc[0] == htype else 0

        # One-Hot: loan_intent
        all_intents = ['DEBTCONSOLIDATION', 'EDUCATION', 'HOMEIMPROVEMENT',
                       'MEDICAL', 'PERSONAL', 'VENTURE']
        intent = df['loan_intent'].iloc[0]
        for itype in all_intents[1:]:  # drop_first: 跳过第一个(DEBTCONSOLIDATION)
            col = f'intent_{itype}'
            df[col] = 1 if intent == itype else 0

        # Ordinal encodings
        if 'age_group' in self.label_encoders:
            df['age_group_encoded'] = df['age_group'].map(self.label_encoders['age_group'])
        else:
            age_order = {'young': 0, 'adult': 1, 'middle': 2, 'senior': 3}
            df['age_group_encoded'] = df['age_group'].map(age_order)

        if 'income_level' in self.label_encoders:
            df['income_level_encoded'] = df['income_level'].map(self.label_encoders['income_level'])
        else:
            income_order = {'low': 0, 'med_low': 1, 'med_high': 2, 'high': 3}
            df['income_level_encoded'] = df['income_level'].map(income_order)

        if 'lir_level' in self.label_encoders:
            df['lir_level_encoded'] = df['lir_level'].map(self.label_encoders['lir_level'])
        else:
            lir_order = {'very_low': 0, 'low': 1, 'medium': 2, 'high': 3}
            df['lir_level_encoded'] = df['lir_level'].map(lir_order)

        return df

    def _align_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """确保列名和顺序与训练时完全一致"""
        X = pd.DataFrame(0, index=df.index, columns=self.feature_names)
        for col in df.columns:
            if col in X.columns:
                X[col] = df[col].values
        return X


# 延迟加载单例
_feature_processor = None


def get_feature_processor():
    global _feature_processor
    if _feature_processor is None:
        from backend.models.model_loader import model_loader
        _feature_processor = FeatureProcessor(
            scaler=model_loader.get_model('scaler'),
            label_encoders=model_loader.get_model('label_encoders'),
            feature_names=model_loader.get_model('feature_names'),
            fill_params=model_loader.get_model('fill_params'),
        )
    return _feature_processor


feature_processor = get_feature_processor()
