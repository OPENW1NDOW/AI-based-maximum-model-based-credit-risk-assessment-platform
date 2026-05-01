import axios from 'axios';
import type {
  DefaultPredictionResponse,
  FeatureImportance,
  LoanApplication,
  ModelMetrics,
  RiskDistribution,
  RiskExplanationResponse,
} from '../types';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:9000';

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const healthCheck = async () => {
  const response = await apiClient.get('/health');
  return response.data;
};

export const predictDefault = async (
  data: LoanApplication
): Promise<DefaultPredictionResponse> => {
  const response = await apiClient.post('/api/predict/default', data);
  return response.data;
};

export const explainRisk = async (
  data: LoanApplication,
  predictionResult: DefaultPredictionResponse
): Promise<RiskExplanationResponse> => {
  const response = await apiClient.post('/api/explain/risk', {
    application: data,
    prediction_result: {
      default_probability: predictionResult.default_probability,
      credit_score: predictionResult.credit_score,
      risk_level: predictionResult.risk_level,
      model_type: predictionResult.model_type,
      model_auc: predictionResult.model_auc,
    },
  });
  return response.data;
};

export const getModelMetrics = async (): Promise<ModelMetrics> => {
  const response = await apiClient.get('/api/analysis/model/metrics');
  return response.data;
};

export const getFeatureImportance = async (): Promise<FeatureImportance[]> => {
  const response = await apiClient.get('/api/analysis/features/importance');
  return response.data.features;
};

export const getRiskDistribution = async (): Promise<RiskDistribution> => {
  const response = await apiClient.get('/api/analysis/risk/distribution');
  return response.data;
};

export const getStatistics = async () => {
  const response = await apiClient.get('/api/history/statistics');
  return response.data;
};

export const getHourlyTrend = async () => {
  const response = await apiClient.get('/api/history/trend/hourly');
  return response.data;
};

export const getRecords = async (params?: {
  limit?: number;
  start_date?: string;
  end_date?: string;
  risk_level?: string;
  keyword?: string;
}) => {
  const response = await apiClient.get('/api/history/records', { params });
  return response.data;
};

export const getRecordDetail = async (recordId: string) => {
  const response = await apiClient.get(`/api/history/records/${recordId}`);
  return response.data;
};

export const reviewRecord = async (
  recordId: string,
  status: string,
  reviewer?: string,
  comment?: string
) => {
  const response = await apiClient.post(`/api/history/records/${recordId}/review`, {
    status,
    reviewer: reviewer || 'system',
    comment,
  });
  return response.data;
};

export default apiClient;
