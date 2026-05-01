"""
违约预测模型训练
LightGBM (主) + XGBoost (备) 对比训练，含概率校准和元数据保存
"""

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings

from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score,
    f1_score, accuracy_score
)
from imblearn.over_sampling import SMOTE

import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


class DefaultPredictionModel:
    """违约预测模型训练器"""

    def __init__(self, model_type='lightgbm'):
        self.model_type = model_type
        self.model = None
        self.feature_names = None

    def load_data(self, data_dir='../artifacts/processed'):
        print("加载训练数据...")
        data_path = Path(data_dir)

        self.X_train = pd.read_csv(data_path / 'X_train.csv')
        self.X_test = pd.read_csv(data_path / 'X_test.csv')
        self.y_train = pd.read_csv(data_path / 'y_train.csv').values.ravel()
        self.y_test = pd.read_csv(data_path / 'y_test.csv').values.ravel()
        self.feature_names = self.X_train.columns.tolist()

        print(f"训练集: {self.X_train.shape[0]:,} 样本, {self.X_train.shape[1]} 特征")
        print(f"测试集: {self.X_test.shape[0]:,} 样本")
        print(f"违约率 - 训练: {self.y_train.mean():.2%}, 测试: {self.y_test.mean():.2%}")

    def handle_imbalance(self):
        print("SMOTE 处理类别不平衡...")
        smote = SMOTE(random_state=42)
        self.X_train_bal, self.y_train_bal = smote.fit_resample(self.X_train, self.y_train)
        print(f"重采样后: {self.X_train_bal.shape[0]:,} 样本 (违约率: {self.y_train_bal.mean():.2%})")

    def train_model(self):
        print(f"\n训练 {self.model_type.upper()} 模型...")

        if self.model_type == 'lightgbm':
            self.model = lgb.LGBMClassifier(
                n_estimators=300,
                max_depth=7,
                learning_rate=0.03,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=20,
                reg_alpha=0.1,
                reg_lambda=0.1,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )
        else:
            self.model = xgb.XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                gamma=0.1,
                min_child_weight=1,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                n_jobs=-1,
                eval_metric='logloss'
            )

        self.model.fit(self.X_train_bal, self.y_train_bal)
        print("训练完成")

    def evaluate_model(self):
        print("\n" + "=" * 70)
        print(f"{self.model_type.upper()} 模型评估")
        print("=" * 70)

        y_prob = self.model.predict_proba(self.X_test)[:, 1]
        y_pred = self.model.predict(self.X_test)

        print("\n基础指标:")
        print(f"准确率: {accuracy_score(self.y_test, y_pred):.4f}")
        print(f"F1分数: {f1_score(self.y_test, y_pred):.4f}")
        auc = roc_auc_score(self.y_test, y_prob)
        print(f"AUC-ROC: {auc:.4f}")
        ap = average_precision_score(self.y_test, y_prob)
        print(f"AP (平均精确率): {ap:.4f}")

        print("\n分类报告:")
        print(classification_report(self.y_test, y_pred, target_names=['正常', '违约']))

        cm = confusion_matrix(self.y_test, y_pred)
        print("\n混淆矩阵:")
        print(cm)

        fpr, tpr, _ = roc_curve(self.y_test, y_prob)
        ks = max(tpr - fpr)
        print(f"\nKS值: {ks:.4f}")

        return {
            'accuracy': accuracy_score(self.y_test, y_pred),
            'f1': f1_score(self.y_test, y_pred),
            'auc': auc,
            'ap': ap,
            'ks': ks,
            'confusion_matrix': cm.tolist(),
        }

    def compute_calibration_params(self):
        """计算 Platt 缩放参数"""
        y_prob = self.model.predict_proba(self.X_test)[:, 1]
        y_prob = np.clip(y_prob, 1e-6, 1 - 1e-6)

        base_rate = float(self.y_test.mean())

        # 用温度缩放在验证集上搜索最佳温度
        best_temp, best_logloss = 1.0, float('inf')
        logit = np.log(y_prob / (1 - y_prob))
        base_logit = np.log(base_rate / (1 - base_rate))

        for temp in np.arange(0.5, 4.0, 0.1):
            cal_logit = base_logit + (logit - base_logit) / temp
            cal_prob = 1 / (1 + np.exp(-cal_logit))
            cal_prob = np.clip(cal_prob, 1e-6, 1 - 1e-6)
            ll = -np.mean(self.y_test * np.log(cal_prob) + (1 - self.y_test) * np.log(1 - cal_prob))
            if ll < best_logloss:
                best_logloss = ll
                best_temp = temp

        print(f"\n校准参数: base_rate={base_rate:.4f}, temperature={best_temp:.2f}")
        return {'base_rate': base_rate, 'temperature': round(best_temp, 2)}

    def plot_feature_importance(self, output_dir='../artifacts/processed'):
        print("\n绘制特征重要性...")

        importance = self.model.feature_importances_
        fi = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)

        top = fi.head(20)

        plt.figure(figsize=(12, 8))
        plt.barh(range(len(top)), top['importance'].values)
        plt.yticks(range(len(top)), top['feature'].values)
        plt.xlabel('重要性', fontsize=12)
        plt.title(f'{self.model_type.upper()} 特征重要性 Top 20', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()

        output_path = Path(output_dir)
        plt.savefig(output_path / f'{self.model_type}_feature_importance.png',
                    dpi=300, bbox_inches='tight')
        print(f"保存: {self.model_type}_feature_importance.png")
        plt.close()

        return fi

    def plot_roc_pr_curves(self, output_dir='../artifacts/processed'):
        print("绘制 ROC/PR 曲线...")

        y_prob = self.model.predict_proba(self.X_test)[:, 1]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        fpr, tpr, _ = roc_curve(self.y_test, y_prob)
        auc = roc_auc_score(self.y_test, y_prob)
        axes[0].plot(fpr, tpr, label=f'AUC = {auc:.4f}', linewidth=2)
        axes[0].plot([0, 1], [0, 1], 'k--', label='随机分类器')
        axes[0].set_xlabel('假正率 (FPR)', fontsize=11)
        axes[0].set_ylabel('真正率 (TPR)', fontsize=11)
        axes[0].set_title('ROC 曲线', fontsize=13, fontweight='bold')
        axes[0].legend(fontsize=11)
        axes[0].grid(alpha=0.3)

        precision, recall, _ = precision_recall_curve(self.y_test, y_prob)
        ap = average_precision_score(self.y_test, y_prob)
        axes[1].plot(recall, precision, label=f'AP = {ap:.4f}', linewidth=2)
        axes[1].set_xlabel('召回率 (Recall)', fontsize=11)
        axes[1].set_ylabel('精确率 (Precision)', fontsize=11)
        axes[1].set_title('Precision-Recall 曲线', fontsize=13, fontweight='bold')
        axes[1].legend(fontsize=11)
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        output_path = Path(output_dir)
        plt.savefig(output_path / f'{self.model_type}_roc_pr_curves.png',
                    dpi=300, bbox_inches='tight')
        print(f"保存: {self.model_type}_roc_pr_curves.png")
        plt.close()

    def save_model(self, output_dir='../artifacts/models'):
        print("\n保存模型...")
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        model_file = output_path / f'{self.model_type}_default_model.pkl'
        with open(model_file, 'wb') as f:
            pickle.dump(self.model, f, protocol=4)
        print(f"保存: {model_file.name}")

        feature_file = output_path / f'{self.model_type}_feature_names.pkl'
        with open(feature_file, 'wb') as f:
            pickle.dump(self.feature_names, f, protocol=4)
        print(f"保存: {feature_file.name}")


def compute_risk_distribution(y_true, y_prob):
    """计算风险等级分布（基于预测概率）"""
    risk_levels = []
    for p in y_prob:
        if p < 0.15:
            risk_levels.append('低风险')
        elif p < 0.25:
            risk_levels.append('中低风险')
        elif p < 0.40:
            risk_levels.append('中等风险')
        elif p < 0.55:
            risk_levels.append('高风险')
        else:
            risk_levels.append('极高风险')

    from collections import Counter
    return dict(Counter(risk_levels)), len(risk_levels)


def main():
    print("=" * 70)
    print("违约预测模型训练 (LightGBM + XGBoost)")
    print("=" * 70)

    results = {}
    calibration_params = {}

    for model_type in ['lightgbm', 'xgboost']:
        print(f"\n{'='*70}")
        print(f"训练 {model_type.upper()}")
        print(f"{'='*70}")

        m = DefaultPredictionModel(model_type=model_type)
        m.load_data()
        m.handle_imbalance()
        m.train_model()
        metrics = m.evaluate_model()
        m.plot_feature_importance()
        m.plot_roc_pr_curves()
        m.save_model()

        cal_params = m.compute_calibration_params()
        calibration_params[model_type] = cal_params
        results[model_type] = metrics

    print("\n" + "=" * 70)
    print("模型对比")
    print("=" * 70)
    comparison = pd.DataFrame(results).T
    comparison.index.name = 'Model'
    print(comparison.round(4))

    best_model = comparison['auc'].idxmax()
    print(f"\n最佳模型: {best_model.upper()} (AUC = {comparison.loc[best_model, 'auc']:.4f})")

    # 保存校准参数
    cal_file = Path('../artifacts/models') / 'calibration_params.pkl'
    with open(cal_file, 'wb') as f:
        pickle.dump(calibration_params, f, protocol=4)
    print(f"保存: calibration_params.pkl")

    # 保存模型元数据
    y_prob = DefaultPredictionModel(model_type='lightgbm')
    y_prob.load_data()
    y_prob.handle_imbalance()
    y_prob.train_model()
    final_probs = y_prob.model.predict_proba(y_prob.X_test)[:, 1]

    risk_dist, risk_total = compute_risk_distribution(y_prob.y_test, final_probs)

    metadata = {
        'primary_model': 'lightgbm',
        'lightgbm_auc': results['lightgbm']['auc'],
        'xgboost_auc': results['xgboost']['auc'],
        'lightgbm_ks': results['lightgbm']['ks'],
        'xgboost_ks': results['xgboost']['ks'],
        'n_features': len(y_prob.feature_names),
        'train_samples': int(len(y_prob.X_train)),
        'test_samples': int(len(y_prob.X_test)),
        'default_rate_train': float(y_prob.y_train.mean()),
        'default_rate_test': float(y_prob.y_test.mean()),
        'risk_distribution': risk_dist,
        'risk_distribution_total': risk_total,
    }

    meta_file = Path('../artifacts/models') / 'model_metadata.pkl'
    with open(meta_file, 'wb') as f:
        pickle.dump(metadata, f, protocol=4)
    print(f"保存: model_metadata.pkl")

    # 保存风险分布
    risk_file = Path('../artifacts/models') / 'risk_distribution.pkl'
    with open(risk_file, 'wb') as f:
        pickle.dump({
            'distribution': risk_dist,
            'total_count': risk_total,
        }, f, protocol=4)
    print(f"保存: risk_distribution.pkl")

    print("\n" + "=" * 70)
    print("训练完成！")
    print("=" * 70)

    return comparison, calibration_params, metadata


if __name__ == "__main__":
    results = main()
