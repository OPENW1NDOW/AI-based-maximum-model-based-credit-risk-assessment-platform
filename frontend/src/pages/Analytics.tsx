import { useEffect, useState } from 'react';
import { Card, Row, Col, Spin, message } from 'antd';
import ReactECharts from 'echarts-for-react';
import {
  getModelMetrics,
  getFeatureImportance,
  getRiskDistribution,
} from '../services/api';
import type { ModelMetrics, FeatureImportance, RiskDistribution } from '../types';

const Analytics = () => {
  const [loading, setLoading] = useState(true);
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null);
  const [features, setFeatures] = useState<FeatureImportance[]>([]);
  const [distribution, setDistribution] = useState<RiskDistribution | null>(null);

  useEffect(() => {
    loadData();
  }, []);

  const loadData = async () => {
    try {
      const [metricsData, featuresData, distData] = await Promise.all([
        getModelMetrics(),
        getFeatureImportance(),
        getRiskDistribution(),
      ]);

      setMetrics(metricsData);
      setFeatures(featuresData);
      setDistribution(distData);
    } catch (error: any) {
      message.error(`加载数据失败: ${error.message}`);
    } finally {
      setLoading(false);
    }
  };

  const featureImportanceOption = {
    title: { text: '特征重要性分析', left: 'center' },
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
    grid: { left: '15%', right: '10%', bottom: '10%', top: '15%' },
    xAxis: { type: 'value' },
    yAxis: {
      type: 'category',
      data: features.slice(0, 15).map((f) => f.name).reverse(),
    },
    series: [
      {
        type: 'bar',
        data: features.slice(0, 15).map((f) => f.importance).reverse(),
        itemStyle: { color: '#1890ff' },
        label: { show: true, position: 'right', formatter: '{c}' },
      },
    ],
  };

  const riskDistributionOption = {
    title: { text: '风险等级分布', left: 'center' },
    tooltip: { trigger: 'item', formatter: '{b}: {c} ({d}%)' },
    legend: { orient: 'vertical', left: 'left', top: 'middle' },
    series: [
      {
        type: 'pie',
        radius: ['40%', '70%'],
        avoidLabelOverlap: false,
        itemStyle: {
          borderRadius: 10,
          borderColor: '#fff',
          borderWidth: 2,
        },
        label: { show: true, formatter: '{b}: {d}%' },
        data: distribution
          ? Object.entries(distribution.distribution).map(([name, value]) => ({
              name,
              value,
            }))
          : [],
      },
    ],
  };

  const modelMetricsOption = {
    title: { text: '模型性能对比', left: 'center' },
    tooltip: { trigger: 'axis' },
    radar: {
      indicator: [
        { name: 'LightGBM AUC', max: 1 },
        { name: 'XGBoost AUC', max: 1 },
        { name: '评分卡 AUC', max: 1 },
      ],
    },
    series: [
      {
        type: 'radar',
        data: [
          {
            value: metrics
              ? [
                  metrics.lightgbm_auc,
                  metrics.xgboost_auc,
                  metrics.scorecard_auc,
                ]
              : [],
            name: '模型性能',
            areaStyle: { color: 'rgba(24, 144, 255, 0.3)' },
          },
        ],
      },
    ],
  };

  if (loading) {
    return (
      <div style={{ textAlign: 'center', padding: 100 }}>
        <Spin size="large" tip="加载数据中..." />
      </div>
    );
  }

  return (
    <div>
      <Row gutter={[16, 16]}>
        <Col xs={24} md={12} lg={6}>
          <Card title="总样本数" bordered={false}>
            {metrics && (
              <div style={{ fontSize: 28, fontWeight: 'bold' }}>
                {metrics.total_samples.toLocaleString()}
              </div>
            )}
          </Card>
        </Col>

        <Col xs={24} md={12} lg={6}>
          <Card title="特征数" bordered={false}>
            {metrics && (
              <div style={{ fontSize: 28, fontWeight: 'bold', color: '#1890ff' }}>
                {metrics.n_features}
              </div>
            )}
          </Card>
        </Col>

        <Col xs={24} md={12} lg={6}>
          <Card title="历史违约率" bordered={false}>
            {metrics && (
              <div style={{ fontSize: 28, fontWeight: 'bold', color: '#ff4d4f' }}>
                {(metrics.default_rate * 100).toFixed(2)}%
              </div>
            )}
          </Card>
        </Col>

        <Col xs={24} md={12} lg={6}>
          <Card title="LightGBM AUC" bordered={false}>
            {metrics && (
              <div style={{ fontSize: 28, fontWeight: 'bold', color: '#52c41a' }}>
                {metrics.lightgbm_auc.toFixed(4)}
              </div>
            )}
          </Card>
        </Col>
      </Row>

      <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
        <Col xs={24} lg={12}>
          <Card>
            <ReactECharts option={modelMetricsOption} style={{ height: 350 }} />
          </Card>
        </Col>

        <Col xs={24} lg={12}>
          <Card title="模型指标明细">
            {metrics && (
              <div style={{ padding: 16 }}>
                <div style={{ marginBottom: 12 }}>
                  <span style={{ color: '#666' }}>LightGBM AUC：</span>
                  <span style={{ fontWeight: 'bold' }}>{metrics.lightgbm_auc.toFixed(4)}</span>
                </div>
                <div style={{ marginBottom: 12 }}>
                  <span style={{ color: '#666' }}>XGBoost AUC：</span>
                  <span style={{ fontWeight: 'bold' }}>{metrics.xgboost_auc.toFixed(4)}</span>
                </div>
                <div style={{ marginBottom: 12 }}>
                  <span style={{ color: '#666' }}>评分卡 AUC：</span>
                  <span style={{ fontWeight: 'bold' }}>{metrics.scorecard_auc.toFixed(4)}</span>
                </div>
                <div style={{ marginBottom: 12 }}>
                  <span style={{ color: '#666' }}>总样本数：</span>
                  <span style={{ fontWeight: 'bold' }}>{metrics.total_samples.toLocaleString()}</span>
                </div>
                <div>
                  <span style={{ color: '#666' }}>特征数：</span>
                  <span style={{ fontWeight: 'bold' }}>{metrics.n_features}</span>
                </div>
              </div>
            )}
          </Card>
        </Col>
      </Row>

      <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
        <Col xs={24} lg={12}>
          <Card>
            <ReactECharts option={featureImportanceOption} style={{ height: 500 }} />
          </Card>
        </Col>

        <Col xs={24} lg={12}>
          <Card>
            <ReactECharts option={riskDistributionOption} style={{ height: 500 }} />
          </Card>
        </Col>
      </Row>
    </div>
  );
};

export default Analytics;
