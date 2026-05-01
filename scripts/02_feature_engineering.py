"""
特征工程模块
Credit Risk Dataset → 衍生特征 + 交互特征 + 编码 → 标准化
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pickle
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')


class FeatureEngineer:
    """特征工程处理器"""

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        # 训练阶段计算的填充值
        self._emp_length_median = None
        self._int_rate_median_by_grade = {}

    def load_data(self, data_path):
        print(f"加载数据: {data_path}")
        df = pd.read_csv(data_path)
        print(f"数据加载成功: {df.shape[0]:,} 行 x {df.shape[1]} 列")
        return df

    def handle_missing_values(self, df, fit=True):
        """处理缺失值"""
        df = df.copy()
        print("\n处理缺失值...")

        if fit:
            self._emp_length_median = df['person_emp_length'].median()
            for grade in df['loan_grade'].unique():
                mask = df['loan_grade'] == grade
                self._int_rate_median_by_grade[grade] = df.loc[mask, 'loan_int_rate'].median()

        df['person_emp_length'] = df['person_emp_length'].fillna(self._emp_length_median)
        for grade, median_val in self._int_rate_median_by_grade.items():
            mask = (df['loan_grade'] == grade) & (df['loan_int_rate'].isna())
            df.loc[mask, 'loan_int_rate'] = median_val
        # 处理剩余缺失（如果grade不在训练集中）
        overall_median = np.median(list(self._int_rate_median_by_grade.values()))
        df['loan_int_rate'] = df['loan_int_rate'].fillna(overall_median)

        # person_emp_length > 60 的单位转换（月→年）
        df.loc[df['person_emp_length'] > 60, 'person_emp_length'] = (
            df.loc[df['person_emp_length'] > 60, 'person_emp_length'] / 12
        )
        print(f"  填充 person_emp_length 缺失 → median={self._emp_length_median:.1f}")
        print(f"  填充 loan_int_rate 缺失 → 按grade分组中位数")
        return df

    def create_basic_features(self, df):
        """创建基础衍生特征"""
        print("\n创建基础衍生特征...")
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
        })
        df['default_history_flag'] = (df['cb_person_default_on_file'] == 'Y').astype(int)
        df['home_ownership_risk'] = df['person_home_ownership'].map({
            'OWN': 1, 'MORTGAGE': 2, 'RENT': 3, 'OTHER': 4
        })
        df['cred_hist_to_age_ratio'] = df['cb_person_cred_hist_length'] / (df['person_age'] + 1)
        df['income_per_year_of_emp'] = np.where(
            df['person_emp_length'] > 0,
            df['person_income'] / (df['person_emp_length'] + 1),
            df['person_income']
        )
        df['estimated_monthly_payment'] = df['loan_amnt'] * (
            df['loan_int_rate'] / 1200 * (1 + df['loan_int_rate'] / 1200) ** 36
        ) / ((1 + df['loan_int_rate'] / 1200) ** 36 - 1 + 1e-10)
        df['payment_to_income_ratio'] = np.where(
            df['monthly_income'] > 0,
            df['estimated_monthly_payment'] / df['monthly_income'],
            0
        )

        # 年龄分段
        df['age_group'] = pd.cut(
            df['person_age'],
            bins=[0, 25, 35, 50, 150],
            labels=['young', 'adult', 'middle', 'senior']
        )

        # 收入分段
        df['income_level'] = pd.qcut(
            df['person_income'].rank(method='first'),
            q=4,
            labels=['low', 'med_low', 'med_high', 'high']
        )

        # 贷款收入比分段
        df['lir_level'] = pd.cut(
            df['loan_to_income_ratio'],
            bins=[0, 0.15, 0.25, 0.40, 100],
            labels=['very_low', 'low', 'medium', 'high']
        )

        print(f"  创建了 {df.shape[1] - 12} 个衍生特征")
        return df

    def create_interaction_features(self, df):
        """创建交互特征"""
        print("\n创建交互特征...")
        df = df.copy()

        df['age_credit_interaction'] = df['person_age'] * df['cb_person_cred_hist_length']
        df['income_loan_interaction'] = (df['person_income'] * df['loan_percent_income'])
        df['grade_rate_interaction'] = df['loan_grade_ordinal'] * df['loan_int_rate']
        df['default_income_interaction'] = df['default_history_flag'] * df['person_income']
        df['emp_home_interaction'] = df['person_emp_length'] * df['home_ownership_risk']
        df['age_emp_interaction'] = df['person_age'] * df['person_emp_length']
        df['grade_income_interaction'] = df['loan_grade_ordinal'] * np.log1p(df['person_income'])

        print(f"  创建了 7 个交互特征")
        return df

    def encode_categorical_features(self, df, fit=True):
        """编码分类特征"""
        print("\n编码分类特征...")
        df = df.copy()

        # One-Hot: person_home_ownership
        home_dummies = pd.get_dummies(df['person_home_ownership'], prefix='home', drop_first=True)
        df = pd.concat([df, home_dummies], axis=1)

        # One-Hot: loan_intent
        intent_dummies = pd.get_dummies(df['loan_intent'], prefix='intent', drop_first=True)
        df = pd.concat([df, intent_dummies], axis=1)

        # Ordinal: age_group
        age_order = {'young': 0, 'adult': 1, 'middle': 2, 'senior': 3}
        self.label_encoders['age_group'] = age_order
        df['age_group_encoded'] = df['age_group'].map(age_order)

        # Ordinal: income_level
        income_order = {'low': 0, 'med_low': 1, 'med_high': 2, 'high': 3}
        self.label_encoders['income_level'] = income_order
        df['income_level_encoded'] = df['income_level'].map(income_order)

        # Ordinal: lir_level
        lir_order = {'very_low': 0, 'low': 1, 'medium': 2, 'high': 3}
        self.label_encoders['lir_level'] = lir_order
        df['lir_level_encoded'] = df['lir_level'].map(lir_order)

        print(f"  编码完成: {len(home_dummies.columns)} home + {len(intent_dummies.columns)} intent one-hot, 3 ordinal")
        return df

    def select_features_for_modeling(self, df):
        """选择用于建模的特征列"""
        exclude_cols = [
            'loan_status',  # target
            'person_home_ownership', 'loan_intent', 'loan_grade',
            'cb_person_default_on_file',
            'age_group', 'income_level', 'lir_level',  # encoded originals
        ]
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [col for col in numerical_cols if col not in exclude_cols]
        return feature_cols

    def prepare_train_test_data(self, df, test_size=0.2, random_state=42):
        print("\n准备训练/测试数据...")

        feature_cols = self.select_features_for_modeling(df)
        self.feature_names = feature_cols

        X = df[feature_cols]
        y = df['loan_status']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        print(f"训练集: {X_train.shape[0]:,} 样本, {X_train.shape[1]} 特征")
        print(f"测试集: {X_test.shape[0]:,} 样本")
        print(f"违约率: 训练 {y_train.mean():.2%}, 测试 {y_test.mean():.2%}")

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_cols, index=X_train.index)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_cols, index=X_test.index)

        return X_train_scaled, X_test_scaled, y_train, y_test

    def save_artifacts(self, output_dir='../artifacts/models'):
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        with open(output_path / 'scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f, protocol=4)
        print("保存: scaler.pkl")

        with open(output_path / 'label_encoders.pkl', 'wb') as f:
            pickle.dump(self.label_encoders, f, protocol=4)
        print("保存: label_encoders.pkl")

        with open(output_path / 'feature_names.pkl', 'wb') as f:
            pickle.dump(self.feature_names, f, protocol=4)
        print("保存: feature_names.pkl")

        # 保存缺失值填充参数
        fill_params = {
            'emp_length_median': self._emp_length_median,
            'int_rate_median_by_grade': self._int_rate_median_by_grade,
        }
        with open(output_path / 'fill_params.pkl', 'wb') as f:
            pickle.dump(fill_params, f, protocol=4)
        print("保存: fill_params.pkl")


def main():
    print("=" * 80)
    print("特征工程处理流程")
    print("=" * 80)

    fe = FeatureEngineer()
    df = fe.load_data('../artifacts/raw/credit_risk_dataset.csv')

    df = fe.handle_missing_values(df, fit=True)
    df = fe.create_basic_features(df)
    df = fe.create_interaction_features(df)
    df = fe.encode_categorical_features(df, fit=True)

    X_train, X_test, y_train, y_test = fe.prepare_train_test_data(df)

    print("\n保存处理后的数据...")
    output_dir = Path('../artifacts/processed')
    output_dir.mkdir(exist_ok=True)

    df.to_csv(output_dir / 'loan_data_processed.csv', index=False)
    X_train.to_csv(output_dir / 'X_train.csv', index=False)
    X_test.to_csv(output_dir / 'X_test.csv', index=False)
    y_train.to_csv(output_dir / 'y_train.csv', index=False)
    y_test.to_csv(output_dir / 'y_test.csv', index=False)
    print("保存: loan_data_processed.csv, X_train/test.csv, y_train/test.csv")

    fe.save_artifacts()

    print(f"\n特征工程总结:")
    print(f"  原始特征数: 12 (含目标变量)")
    print(f"  最终特征数: {len(fe.feature_names)}")
    print(f"  训练样本数: {X_train.shape[0]:,}")
    print(f"  测试样本数: {X_test.shape[0]:,}")
    print(f"  训练集违约率: {y_train.mean():.2%}")
    print(f"  测试集违约率: {y_test.mean():.2%}")

    print("\n" + "=" * 80)
    print("特征工程完成！")
    print("=" * 80)

    return df, X_train, X_test, y_train, y_test, fe


if __name__ == "__main__":
    df, X_train, X_test, y_train, y_test, fe = main()
