"""
数据探索性分析 (EDA)
对 Credit Risk Dataset 进行全面的描述性统计和可视化分析
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
sns.set_palette("husl")


class CreditDataExplorer:
    """信贷数据探索分析器"""

    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.load_data()

    def load_data(self):
        print(f"加载数据: {self.data_path}")
        self.df = pd.read_csv(self.data_path)
        print(f"数据加载成功！形状: {self.df.shape}")
        print(f"  样本数: {self.df.shape[0]:,}")
        print(f"  特征数: {self.df.shape[1]}")

    def basic_info(self):
        print("\n" + "=" * 70)
        print("数据基本信息")
        print("=" * 70)

        print("\n1. 数据类型分布:")
        print(self.df.dtypes)

        print("\n2. 缺失值统计:")
        missing = self.df.isnull().sum()
        if missing.sum() == 0:
            print("   无缺失值")
        else:
            for col, cnt in missing[missing > 0].items():
                print(f"   {col}: {cnt} ({cnt/len(self.df)*100:.2f}%)")

        duplicates = self.df.duplicated().sum()
        print(f"\n3. 重复行数: {duplicates}")

        print("\n4. 目标变量 (loan_status) 分布:")
        target_counts = self.df['loan_status'].value_counts()
        target_pct = self.df['loan_status'].value_counts(normalize=True) * 100
        print(f"   正常还款 (0): {target_counts[0]:,} ({target_pct[0]:.2f}%)")
        print(f"   违约 (1): {target_counts[1]:,} ({target_pct[1]:.2f}%)")
        print(f"   违约率: {target_pct[1]:.2f}%")

        return {
            'shape': self.df.shape,
            'missing': missing.sum(),
            'duplicates': duplicates,
            'default_rate': target_pct[1]
        }

    def numerical_analysis(self):
        print("\n" + "=" * 70)
        print("数值特征统计分析")
        print("=" * 70)

        numerical_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()

        desc = self.df[numerical_cols].describe()
        print("\n统计摘要:")
        print(desc.round(2))

        print("\n分布形态 (偏度/峰度):")
        print(f"{'特征':<30} {'偏度':<10} {'峰度':<10}")
        print("-" * 50)
        for col in numerical_cols:
            skew = self.df[col].skew()
            kurt = self.df[col].kurtosis()
            print(f"{col:<30} {skew:<10.2f} {kurt:<10.2f}")

        # 异常值检查
        print("\n异常值检查 (person_emp_length > 60 可能表示输入单位为月):")
        long_emp = (self.df['person_emp_length'] > 60).sum()
        print(f"   工作年限 > 60年: {long_emp} ({long_emp/len(self.df)*100:.2f}%)")
        neg_age = (self.df['person_age'] < 18).sum()
        print(f"   年龄 < 18岁: {neg_age}")
        very_old = (self.df['person_age'] > 100).sum()
        print(f"   年龄 > 100岁: {very_old}")

        return desc

    def categorical_analysis(self):
        print("\n" + "=" * 70)
        print("分类特征分析")
        print("=" * 70)

        categorical_cols = self.df.select_dtypes(include=['object']).columns.tolist()

        for col in categorical_cols:
            print(f"\n特征: {col}")
            vc = self.df[col].value_counts()
            print(vc)
            print(f"唯一值数量: {self.df[col].nunique()}")

        # loan_grade 违约率分析
        print("\n不同信用等级的违约率:")
        grade_default = self.df.groupby('loan_grade')['loan_status'].agg([
            ('总数', 'count'),
            ('违约数', 'sum'),
            ('违约率%', lambda x: x.mean() * 100)
        ]).sort_values('违约率%', ascending=False)
        print(grade_default.round(2))

        # loan_intent 违约率分析
        print("\n不同贷款目的的违约率:")
        intent_default = self.df.groupby('loan_intent')['loan_status'].agg([
            ('总数', 'count'),
            ('违约数', 'sum'),
            ('违约率%', lambda x: x.mean() * 100)
        ]).sort_values('违约率%', ascending=False)
        print(intent_default.round(2))

        # home_ownership 违约率分析
        print("\n不同房产状况的违约率:")
        home_default = self.df.groupby('person_home_ownership')['loan_status'].agg([
            ('总数', 'count'),
            ('违约数', 'sum'),
            ('违约率%', lambda x: x.mean() * 100)
        ]).sort_values('违约率%', ascending=False)
        print(home_default.round(2))

        # cb_person_default_on_file 违约率分析
        print("\n历史违约 vs 当前违约:")
        hist_default = self.df.groupby('cb_person_default_on_file')['loan_status'].agg([
            ('总数', 'count'),
            ('违约数', 'sum'),
            ('违约率%', lambda x: x.mean() * 100)
        ])
        print(hist_default.round(2))

    def correlation_analysis(self):
        print("\n" + "=" * 70)
        print("特征相关性分析")
        print("=" * 70)

        numerical_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        # 移除 loan_status 避免信息泄露
        corr = self.df[numerical_cols].corr()
        target_corr = corr['loan_status'].drop('loan_status').sort_values(ascending=False)
        print("\n与违约风险的相关性排序:")
        print(target_corr)

        return corr

    def risk_segmentation(self):
        print("\n" + "=" * 70)
        print("风险分层分析")
        print("=" * 70)

        # 年龄分层
        print("\n1. 年龄分层:")
        self.df['age_group'] = pd.cut(
            self.df['person_age'],
            bins=[0, 25, 35, 45, 60, 150],
            labels=['<25', '25-35', '35-45', '45-60', '60+']
        )
        age_analysis = self.df.groupby('age_group', observed=True)['loan_status'].agg([
            ('样本数', 'count'),
            ('违约数', 'sum'),
            ('违约率%', lambda x: x.mean() * 100)
        ])
        print(age_analysis.round(2))

        # 收入分层
        print("\n2. 收入分层:")
        self.df['income_group'] = pd.qcut(
            self.df['person_income'],
            q=4,
            labels=['低收入', '中低收入', '中高收入', '高收入']
        )
        income_analysis = self.df.groupby('income_group', observed=True)['loan_status'].agg([
            ('样本数', 'count'),
            ('违约数', 'sum'),
            ('违约率%', lambda x: x.mean() * 100)
        ])
        print(income_analysis.round(2))

        # 贷款占收入比分层
        print("\n3. 贷款收入比分层:")
        self.df['loan_income_ratio_group'] = pd.cut(
            self.df['loan_percent_income'],
            bins=[0, 0.15, 0.25, 0.40, 1.0],
            labels=['<15%', '15-25%', '25-40%', '>40%']
        )
        lir_analysis = self.df.groupby('loan_income_ratio_group', observed=True)['loan_status'].agg([
            ('样本数', 'count'),
            ('违约数', 'sum'),
            ('违约率%', lambda x: x.mean() * 100)
        ])
        print(lir_analysis.round(2))

    def visualize_distributions(self, output_dir='../artifacts/processed'):
        print("\n" + "=" * 70)
        print("生成数据分布可视化图表")
        print("=" * 70)

        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        # 1. 目标变量分布
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        target_counts = self.df['loan_status'].value_counts()
        axes[0].bar(['正常还款', '违约'], target_counts.values, color=['#2ecc71', '#e74c3c'])
        axes[0].set_ylabel('样本数量', fontsize=12)
        axes[0].set_title('贷款违约分布', fontsize=14, fontweight='bold')
        for i, v in enumerate(target_counts.values):
            axes[0].text(i, v + 100, f'{v:,}\n({v/len(self.df)*100:.1f}%)',
                        ha='center', fontsize=11)
        axes[1].pie(target_counts.values, labels=['正常还款', '违约'], autopct='%1.1f%%',
                    colors=['#2ecc71', '#e74c3c'], startangle=90)
        axes[1].set_title('违约比例', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_path / 'target_distribution.png', dpi=300, bbox_inches='tight')
        print("保存: target_distribution.png")
        plt.close()

        # 2. 数值特征分布
        numerical_cols = ['person_age', 'person_income', 'person_emp_length',
                          'loan_amnt', 'loan_int_rate', 'loan_percent_income',
                          'cb_person_cred_hist_length']
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.ravel()
        for idx, col in enumerate(numerical_cols):
            data = self.df[col].dropna()
            # Winsorize for visualization
            q99 = data.quantile(0.99)
            data_plot = data[data <= q99]
            axes[idx].hist(data_plot, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
            axes[idx].set_xlabel(col, fontsize=10)
            axes[idx].set_ylabel('频数', fontsize=10)
            axes[idx].set_title(f'{col} 分布', fontsize=11, fontweight='bold')
            axes[idx].grid(axis='y', alpha=0.3)
        # 隐藏多余的subplot
        axes[-1].set_visible(False)
        plt.tight_layout()
        plt.savefig(output_path / 'numerical_distributions.png', dpi=300, bbox_inches='tight')
        print("保存: numerical_distributions.png")
        plt.close()

        # 3. 相关性热图
        numerical_all = self.df.select_dtypes(include=[np.number]).columns.tolist()
        corr_matrix = self.df[numerical_all].corr()
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                    center=0, square=True, linewidths=1, ax=ax,
                    cbar_kws={"shrink": 0.8})
        ax.set_title('特征相关性热图', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(output_path / 'correlation_heatmap.png', dpi=300, bbox_inches='tight')
        print("保存: correlation_heatmap.png")
        plt.close()

        # 4. 风险因素对比
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        # loan_int_rate vs status
        self.df.boxplot(column='loan_int_rate', by='loan_status', ax=axes[0, 0])
        axes[0, 0].set_xlabel('违约状态', fontsize=11)
        axes[0, 0].set_ylabel('利率 (%)', fontsize=11)
        axes[0, 0].set_title('利率 vs 违约状态', fontsize=12, fontweight='bold')
        # loan_percent_income vs status
        self.df.boxplot(column='loan_percent_income', by='loan_status', ax=axes[0, 1])
        axes[0, 1].set_xlabel('违约状态', fontsize=11)
        axes[0, 1].set_ylabel('贷款占收入比', fontsize=11)
        axes[0, 1].set_title('贷款收入比 vs 违约状态', fontsize=12, fontweight='bold')
        # person_income vs status
        self.df.boxplot(column='person_income', by='loan_status', ax=axes[1, 0])
        axes[1, 0].set_xlabel('违约状态', fontsize=11)
        axes[1, 0].set_ylabel('年收入', fontsize=11)
        axes[1, 0].set_title('收入 vs 违约状态', fontsize=12, fontweight='bold')
        # person_age vs status
        self.df.boxplot(column='person_age', by='loan_status', ax=axes[1, 1])
        axes[1, 1].set_xlabel('违约状态', fontsize=11)
        axes[1, 1].set_ylabel('年龄', fontsize=11)
        axes[1, 1].set_title('年龄 vs 违约状态', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_path / 'risk_factors_comparison.png', dpi=300, bbox_inches='tight')
        print("保存: risk_factors_comparison.png")
        plt.close()

        # 5. loan_intent 分析
        intent_default = self.df.groupby('loan_intent')['loan_status'].agg([
            ('total', 'count'),
            ('defaults', 'sum')
        ])
        intent_default['default_rate'] = (intent_default['defaults'] /
                                          intent_default['total'] * 100)
        intent_default = intent_default.sort_values('default_rate', ascending=True)

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        axes[0].barh(intent_default.index, intent_default['total'], color='steelblue')
        axes[0].set_xlabel('样本数量', fontsize=11)
        axes[0].set_title('不同贷款目的的样本分布', fontsize=12, fontweight='bold')
        axes[0].grid(axis='x', alpha=0.3)
        colors = ['#2ecc71' if x < 20 else '#f39c12' if x < 25 else '#e74c3c'
                  for x in intent_default['default_rate']]
        axes[1].barh(intent_default.index, intent_default['default_rate'], color=colors)
        axes[1].set_xlabel('违约率 (%)', fontsize=11)
        axes[1].set_title('不同贷款目的的违约率', fontsize=12, fontweight='bold')
        axes[1].grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path / 'loan_intent_analysis.png', dpi=300, bbox_inches='tight')
        print("保存: loan_intent_analysis.png")
        plt.close()

        print(f"\n所有图表已保存至: {output_path.absolute()}")

    def generate_report(self, output_path='../artifacts/processed/eda_report.txt'):
        print("\n" + "=" * 70)
        print("生成EDA分析报告")
        print("=" * 70)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("Credit Risk Dataset 探索性分析报告\n")
            f.write("=" * 80 + "\n\n")

            f.write("一、数据概览\n")
            f.write("-" * 80 + "\n")
            f.write(f"数据集大小: {self.df.shape[0]:,} 行 x {self.df.shape[1]} 列\n")
            f.write(f"缺失值总计: {self.df.isnull().sum().sum()}\n")
            f.write(f"  person_emp_length: {self.df['person_emp_length'].isnull().sum()} "
                    f"({self.df['person_emp_length'].isnull().mean()*100:.2f}%)\n")
            f.write(f"  loan_int_rate: {self.df['loan_int_rate'].isnull().sum()} "
                    f"({self.df['loan_int_rate'].isnull().mean()*100:.2f}%)\n")
            f.write(f"重复行: {self.df.duplicated().sum()}\n\n")

            f.write("二、目标变量分析\n")
            f.write("-" * 80 + "\n")
            target_dist = self.df['loan_status'].value_counts()
            target_pct = self.df['loan_status'].value_counts(normalize=True) * 100
            f.write(f"正常还款: {target_dist[0]:,} ({target_pct[0]:.2f}%)\n")
            f.write(f"违约: {target_dist[1]:,} ({target_pct[1]:.2f}%)\n")
            f.write(f"违约率: {target_pct[1]:.2f}%\n\n")

            f.write("三、数值特征统计\n")
            f.write("-" * 80 + "\n")
            f.write(self.df.describe().to_string())
            f.write("\n\n")

            f.write("四、关键发现\n")
            f.write("-" * 80 + "\n")
            f.write(f"1. 数据规模: 32,581条记录, 12个特征\n")
            f.write(f"2. 违约率: {target_pct[1]:.2f}%, 存在中等程度的类别不平衡\n")
            f.write("3. 缺失情况: person_emp_length (~3%), loan_int_rate (~10%)\n")
            f.write("4. 异常值: person_emp_length部分值单位为月而非年(>60)\n")
            f.write("5. 关键预测因子: loan_int_rate, loan_percent_income, "
                    "cb_person_default_on_file 与违约强相关\n")
            f.write("6. 信用等级(loan_grade)呈现明显的单调违约趋势\n")

        print(f"报告已保存至: {output_path}")


def main():
    data_path = "../artifacts/raw/credit_risk_dataset.csv"
    explorer = CreditDataExplorer(data_path)
    explorer.basic_info()
    explorer.numerical_analysis()
    explorer.categorical_analysis()
    explorer.correlation_analysis()
    explorer.risk_segmentation()
    explorer.visualize_distributions()
    explorer.generate_report()

    print("\n" + "=" * 70)
    print("数据探索性分析完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()
