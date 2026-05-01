/**
 * API类型定义 — Credit Risk Dataset
 */

// 贷款申请数据 (11字段)
export interface LoanApplication {
  person_age: number;
  person_income: number;
  person_home_ownership: string;
  person_emp_length: number;
  loan_intent: string;
  loan_grade: string;
  loan_amnt: number;
  loan_int_rate: number;
  loan_percent_income: number;
  cb_person_default_on_file: string;
  cb_person_cred_hist_length: number;
}

// 违约预测响应
export interface DefaultPredictionResponse {
  default_probability: number;
  risk_level: string;
  credit_score: number;
  model_type: string;
  model_auc: number;
}

// 风险解释响应
export interface RiskExplanationResponse {
  explanation: string;
  generated_by: string;
}

// 模型指标
export interface ModelMetrics {
  lightgbm_auc: number;
  xgboost_auc: number;
  scorecard_auc: number;
  total_samples: number;
  default_rate: number;
  n_features: number;
}

// 特征重要性
export interface FeatureImportance {
  name: string;
  importance: number;
  rank: number;
}

// 风险分布
export interface RiskDistribution {
  distribution: {
    [key: string]: number;
  };
  total_count: number;
}
