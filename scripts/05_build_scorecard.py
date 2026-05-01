"""
评分卡模型构建
WOE 分箱 + Logistic Regression 构建标准信用评分卡
"""

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


class ScorecardModel:
    """评分卡模型"""

    def __init__(self, base_score=600, pdo=50, base_odds=50):
        """
        base_score: 基准分（base_odds 对应的分数）
        pdo: Points to Double Odds（翻倍所需分数）
        base_odds: 基准 odds（Good:Bad = 50:1 ≈ 2% 违约率）
        """
        self.base_score = base_score
        self.pdo = pdo
        self.base_odds = base_odds
        self.model = None
        self.woe_mapping = {}
        self.selected_features = []
        self.iv_values = None

    def load_data(self, data_dir='../artifacts/processed'):
        print("加载数据...")
        data_path = Path(data_dir)

        self.X_train = pd.read_csv(data_path / 'X_train.csv')
        self.X_test = pd.read_csv(data_path / 'X_test.csv')
        self.y_train = pd.read_csv(data_path / 'y_train.csv').values.ravel()
        self.y_test = pd.read_csv(data_path / 'y_test.csv').values.ravel()

        print(f"训练集: {self.X_train.shape[0]:,} 样本, {self.X_train.shape[1]} 特征")
        print(f"测试集: {self.X_test.shape[0]:,} 样本")
        print(f"违约率: 训练 {self.y_train.mean():.2%}, 测试 {self.y_test.mean():.2%}")

    def calculate_woe_iv(self, X, y, feature, bins=5):
        """计算单个特征的 WOE 和 IV"""
        df = pd.DataFrame({feature: X[feature], 'target': y})

        try:
            df['bin'] = pd.qcut(df[feature], q=bins, duplicates='drop')
        except ValueError:
            return None, 0.0

        grouped = df.groupby('bin', observed=True)

        woe_df = pd.DataFrame({
            'total': grouped.size().values,
            'bad': grouped['target'].sum().values,
        }, index=grouped.size().index)
        woe_df['good'] = woe_df['total'] - woe_df['bad']

        total_good = woe_df['good'].sum()
        total_bad = woe_df['bad'].sum()

        if total_good == 0 or total_bad == 0:
            return None, 0.0

        woe_df['good_dist'] = woe_df['good'] / total_good
        woe_df['bad_dist'] = woe_df['bad'] / total_bad

        woe_df['good_dist'] = woe_df['good_dist'].clip(lower=0.0001)
        woe_df['bad_dist'] = woe_df['bad_dist'].clip(lower=0.0001)

        woe_df['woe'] = np.log(woe_df['good_dist'] / woe_df['bad_dist'])
        woe_df['iv'] = (woe_df['good_dist'] - woe_df['bad_dist']) * woe_df['woe']

        iv = woe_df['iv'].sum()
        return woe_df, iv

    def select_features_by_iv(self, threshold=0.02):
        print(f"\n计算特征 IV 值 (阈值 >= {threshold})...")
        iv_dict = {}

        for feature in self.X_train.columns:
            result, iv = self.calculate_woe_iv(self.X_train, self.y_train, feature)
            if result is not None:
                iv_dict[feature] = iv

        iv_df = pd.DataFrame(list(iv_dict.items()), columns=['feature', 'iv'])
        iv_df = iv_df.sort_values('iv', ascending=False)

        print(f"\nIV 值 Top 10:")
        for _, row in iv_df.head(10).iterrows():
            print(f"  {row['feature']:<40} IV={row['iv']:.4f}")

        selected = iv_df[iv_df['iv'] >= threshold]['feature'].tolist()
        print(f"\n选择特征数: {len(selected)} / {len(self.X_train.columns)}")

        self.selected_features = selected
        self.iv_values = iv_df
        return selected

    def apply_woe_transformation(self):
        print("\n应用 WOE 转换...")

        X_train_woe = pd.DataFrame(index=self.X_train.index)
        X_test_woe = pd.DataFrame(index=self.X_test.index)

        for feature in self.selected_features:
            woe_df, _ = self.calculate_woe_iv(self.X_train, self.y_train, feature)
            if woe_df is None:
                continue

            mapping = {}
            for bin_val, row in woe_df.iterrows():
                mapping[bin_val] = row['woe']
            self.woe_mapping[feature] = mapping

            train_binned = pd.cut(
                self.X_train[feature],
                bins=[woe_df.index[0].left] + [b.right for b in woe_df.index],
                include_lowest=True
            )
            X_train_woe[feature] = train_binned.map(mapping).fillna(0)

            test_binned = pd.cut(
                self.X_test[feature],
                bins=[woe_df.index[0].left] + [b.right for b in woe_df.index],
                include_lowest=True
            )
            X_test_woe[feature] = test_binned.map(mapping).fillna(0)

        print(f"WOE 转换完成: {X_train_woe.shape[1]} 特征")

        self.X_train_woe = X_train_woe
        self.X_test_woe = X_test_woe

    def train_logistic_model(self):
        print("\n训练 Logistic Regression...")

        self.model = LogisticRegression(
            penalty='l2',
            C=1.0,
            solver='liblinear',
            max_iter=1000,
            random_state=42
        )
        self.model.fit(self.X_train_woe, self.y_train)
        print("训练完成")

    def calculate_scorecard(self):
        """计算评分卡"""
        print("\n计算评分卡...")

        factor = self.pdo / np.log(2)
        offset = self.base_score - factor * np.log(self.base_odds)

        intercept = self.model.intercept_[0]
        coefficients = self.model.coef_[0]

        self.base_score_calc = offset + factor * intercept
        self.factor = factor

        # 每个特征的各分箱分数
        self.feature_scores = {}
        for idx, feature in enumerate(self.X_train_woe.columns):
            coef = coefficients[idx]
            if feature in self.woe_mapping:
                bin_scores = {}
                for bin_range, woe in self.woe_mapping[feature].items():
                    bin_scores[str(bin_range)] = round(-factor * coef * woe, 1)
                self.feature_scores[feature] = bin_scores

        print(f"基础分 (intercept): {self.base_score_calc:.1f}")
        print(f"转换因子: {factor:.4f}")

    def predict_score(self, X):
        """预测信用分数"""
        X_woe = pd.DataFrame(index=X.index)

        for feature in self.selected_features:
            if feature in self.woe_mapping and feature in X.columns:
                try:
                    woe_keys = list(self.woe_mapping[feature].keys())
                    right_edges = [b.right for b in woe_keys]
                    left_edge = woe_keys[0].left
                    bins = [left_edge] + right_edges
                    binned = pd.cut(X[feature], bins=bins, include_lowest=True)
                    X_woe[feature] = binned.map(self.woe_mapping[feature]).fillna(0)
                except Exception:
                    X_woe[feature] = 0

        log_odds = self.model.decision_function(X_woe)
        scores = self.base_score_calc - self.factor * log_odds

        return np.clip(scores, 300, 850).astype(int)

    def evaluate_model(self):
        print("\n" + "=" * 70)
        print("评分卡模型评估")
        print("=" * 70)

        y_prob = self.model.predict_proba(self.X_test_woe)[:, 1]
        y_pred = self.model.predict(self.X_test_woe)
        test_scores = self.predict_score(self.X_test)

        auc = roc_auc_score(self.y_test, y_prob)
        print(f"\nAUC: {auc:.4f}")
        print("\n分类报告:")
        print(classification_report(self.y_test, y_pred, target_names=['正常', '违约']))

        print("\n信用分数统计:")
        print(f"  最小/最大: {test_scores.min()}/{test_scores.max()}")
        print(f"  均值/中位数: {test_scores.mean():.0f}/{np.median(test_scores):.0f}")
        print(f"  正常客户均分: {test_scores[self.y_test == 0].mean():.0f}")
        print(f"  违约客户均分: {test_scores[self.y_test == 1].mean():.0f}")

        # 分数分布
        score_bins = [300, 500, 550, 600, 650, 700, 750, 850]
        score_labels = ['300-500', '500-550', '550-600', '600-650', '650-700', '700-750', '750-850']
        score_counts = pd.cut(test_scores, bins=score_bins, labels=score_labels).value_counts().to_dict()

        return {
            'auc': auc,
            'scores': test_scores,
            'score_distribution': {k: int(v) for k, v in score_counts.items()},
            'min_score': int(test_scores.min()),
            'max_score': int(test_scores.max()),
            'mean_score': float(test_scores.mean()),
            'median_score': float(np.median(test_scores)),
            'good_mean_score': float(test_scores[self.y_test == 0].mean()),
            'bad_mean_score': float(test_scores[self.y_test == 1].mean()),
        }

    def plot_score_distribution(self, output_dir='../artifacts/processed'):
        print("\n绘制分数分布...")

        train_scores = self.predict_score(self.X_train)
        test_scores = self.predict_score(self.X_test)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].hist(train_scores[self.y_train == 0], bins=40, alpha=0.6, label='正常')
        axes[0].hist(train_scores[self.y_train == 1], bins=40, alpha=0.6, label='违约')
        axes[0].set_xlabel('信用分数', fontsize=11)
        axes[0].set_ylabel('频数', fontsize=11)
        axes[0].set_title('训练集分数分布', fontsize=13, fontweight='bold')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].hist(test_scores[self.y_test == 0], bins=40, alpha=0.6, label='正常')
        axes[1].hist(test_scores[self.y_test == 1], bins=40, alpha=0.6, label='违约')
        axes[1].set_xlabel('信用分数', fontsize=11)
        axes[1].set_ylabel('频数', fontsize=11)
        axes[1].set_title('测试集分数分布', fontsize=13, fontweight='bold')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        output_path = Path(output_dir)
        plt.savefig(output_path / 'scorecard_distribution.png', dpi=300, bbox_inches='tight')
        print("保存: scorecard_distribution.png")
        plt.close()

    def save_model(self, output_dir='../artifacts/models'):
        print("\n保存评分卡模型...")
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        with open(output_path / 'scorecard_model.pkl', 'wb') as f:
            pickle.dump(self.model, f, protocol=4)
        print("保存: scorecard_model.pkl")

        with open(output_path / 'scorecard_woe_mapping.pkl', 'wb') as f:
            pickle.dump(self.woe_mapping, f, protocol=4)
        print("保存: scorecard_woe_mapping.pkl")

        params = {
            'base_score': self.base_score,
            'pdo': self.pdo,
            'base_odds': self.base_odds,
            'base_score_calc': self.base_score_calc,
            'factor': self.factor,
            'selected_features': self.selected_features,
            'feature_scores': self.feature_scores,
        }
        with open(output_path / 'scorecard_params.pkl', 'wb') as f:
            pickle.dump(params, f, protocol=4)
        print("保存: scorecard_params.pkl")

        with open(output_path / 'scorecard_feature_names.pkl', 'wb') as f:
            pickle.dump(self.selected_features, f, protocol=4)
        print("保存: scorecard_feature_names.pkl")


def main():
    print("=" * 70)
    print("信用评分卡模型构建")
    print("=" * 70)

    sc = ScorecardModel(base_score=600, pdo=50, base_odds=50)
    sc.load_data()
    sc.select_features_by_iv(threshold=0.02)
    sc.apply_woe_transformation()
    sc.train_logistic_model()
    sc.calculate_scorecard()
    results = sc.evaluate_model()
    sc.plot_score_distribution()
    sc.save_model()

    # 将评分卡评估结果合并到 scorecard_params
    params_path = Path('../artifacts/models') / 'scorecard_params.pkl'
    with open(params_path, 'rb') as f:
        params = pickle.load(f)
    params['distribution_stats'] = {
        'min_score': results['min_score'],
        'max_score': results['max_score'],
        'mean_score': results['mean_score'],
        'median_score': results['median_score'],
        'score_ranges': results['score_distribution'],
    }
    with open(params_path, 'wb') as f:
        pickle.dump(params, f, protocol=4)

    print("\n" + "=" * 70)
    print("评分卡构建完成！")
    print("=" * 70)

    return results


if __name__ == "__main__":
    results = main()
