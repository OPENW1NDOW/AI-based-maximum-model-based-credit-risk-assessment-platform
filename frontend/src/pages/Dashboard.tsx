import { useEffect, useState } from 'react';
import { Card, Row, Col, Statistic, Table, Tag, Progress } from 'antd';
import {
  ArrowUpOutlined,
  UserOutlined,
  DollarOutlined,
  WarningOutlined,
  CheckCircleOutlined,
} from '@ant-design/icons';
import ReactECharts from 'echarts-for-react';
import { getModelMetrics, getRiskDistribution, getStatistics, getHourlyTrend, getRecords } from '../services/api';
import type { ModelMetrics, RiskDistribution } from '../types';

const Dashboard = () => {
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null);
  const [distribution, setDistribution] = useState<RiskDistribution | null>(null);
  const [statistics, setStatistics] = useState<any>(null);
  const [hourlyTrend, setHourlyTrend] = useState<any>(null);
  const [recentApplications, setRecentApplications] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadData();
    const interval = setInterval(loadData, 30000);
    return () => clearInterval(interval);
  }, []);

  const loadData = async () => {
    try {
      const [metricsData, distData, statsData, trendData, recordsData] = await Promise.all([
        getModelMetrics(),
        getRiskDistribution(),
        getStatistics(),
        getHourlyTrend(),
        getRecords({ limit: 5 }),
      ]);
      setMetrics(metricsData);
      setDistribution(distData);
      setStatistics(statsData);
      setHourlyTrend(trendData);

      const formattedRecords = recordsData.map((record: any, index: number) => ({
        key: index.toString(),
        id: record.id,
        time: new Date(record.timestamp).toLocaleTimeString('zh-CN'),
        amount: record.application.loan_amnt,
        risk: record.risk_level,
        status: record.review_status || '待审核',
      }));
      setRecentApplications(formattedRecords);
    } catch (error) {
      console.error('加载数据失败:', error);
    } finally {
      setLoading(false);
    }
  };

  const trendOption = {
    title: { text: '今日申请趋势', left: 'center' },
    tooltip: { trigger: 'axis' },
    xAxis: {
      type: 'category',
      data: hourlyTrend?.hours || ['00:00', '04:00', '08:00', '12:00', '16:00', '20:00'],
    },
    yAxis: { type: 'value', name: '申请数' },
    series: [
      {
        name: '申请数',
        type: 'line',
        data: hourlyTrend?.counts || [0, 0, 0, 0, 0, 0],
        smooth: true,
        areaStyle: { color: 'rgba(24, 144, 255, 0.2)' },
        itemStyle: { color: '#1890ff' },
      },
    ],
  };

  const riskAlertOption = {
    title: { text: '风险等级分布', left: 'center' },
    tooltip: { trigger: 'item' },
    series: [
      {
        type: 'pie',
        radius: '60%',
        data: distribution
          ? Object.entries(distribution.distribution).map(([name, value]) => ({
              name,
              value,
            }))
          : [],
        emphasis: {
          itemStyle: {
            shadowBlur: 10,
            shadowOffsetX: 0,
            shadowColor: 'rgba(0, 0, 0, 0.5)',
          },
        },
      },
    ],
  };

  const columns = [
    {
      title: '申请编号',
      dataIndex: 'id',
      key: 'id',
    },
    {
      title: '时间',
      dataIndex: 'time',
      key: 'time',
    },
    {
      title: '金额',
      dataIndex: 'amount',
      key: 'amount',
      render: (amount: number) => `$${amount.toLocaleString()}`,
    },
    {
      title: '风险等级',
      dataIndex: 'risk',
      key: 'risk',
      render: (risk: string) => {
        const colors: Record<string, string> = {
          '低风险': 'green',
          '中低风险': 'blue',
          '中等风险': 'orange',
          '高风险': 'red',
          '极高风险': 'red',
        };
        return <Tag color={colors[risk]}>{risk}</Tag>;
      },
    },
    {
      title: '状态',
      dataIndex: 'status',
      key: 'status',
      render: (status: string) => {
        const colors: Record<string, string> = {
          '已批准': 'success',
          '待审核': 'processing',
          '已拒绝': 'error',
        };
        return <Tag color={colors[status]}>{status}</Tag>;
      },
    },
  ];

  return (
    <div>
      <Row gutter={[16, 16]}>
        <Col xs={24} sm={12} lg={6}>
          <Card loading={loading}>
            <Statistic
              title="今日申请总数"
              value={statistics?.today_count || 0}
              prefix={<UserOutlined />}
              suffix={
                <span style={{ fontSize: 14, color: '#52c41a' }}>
                  <ArrowUpOutlined />
                  {statistics?.total > 0
                    ? ((statistics.today_count / statistics.total) * 100).toFixed(1)
                    : 0}%
                </span>
              }
            />
          </Card>
        </Col>

        <Col xs={24} sm={12} lg={6}>
          <Card loading={loading}>
            <Statistic
              title="批准率"
              value={
                statistics?.total > 0
                  ? ((statistics.approved_count / statistics.total) * 100).toFixed(1)
                  : 0
              }
              suffix="%"
              prefix={<CheckCircleOutlined />}
              valueStyle={{ color: '#52c41a' }}
            />
          </Card>
        </Col>

        <Col xs={24} sm={12} lg={6}>
          <Card loading={loading}>
            <Statistic
              title="平均贷款金额"
              value={statistics?.avg_amount || 0}
              prefix={<DollarOutlined />}
              precision={0}
              suffix="元"
            />
          </Card>
        </Col>

        <Col xs={24} sm={12} lg={6}>
          <Card loading={loading}>
            <Statistic
              title="高风险预警"
              value={statistics?.high_risk_count || 0}
              prefix={<WarningOutlined />}
              valueStyle={{ color: '#ff4d4f' }}
              suffix={
                <span style={{ fontSize: 14, color: '#ff4d4f' }}>
                  <ArrowUpOutlined />
                  {statistics?.total > 0
                    ? ((statistics.high_risk_count / statistics.total) * 100).toFixed(1)
                    : 0}%
                </span>
              }
            />
          </Card>
        </Col>
      </Row>

      <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
        <Col xs={24} lg={12}>
          <Card title="模型性能指标" loading={loading}>
            {metrics && (
              <div>
                <div style={{ marginBottom: 16 }}>
                  <div style={{ marginBottom: 8 }}>
                    <span>LightGBM AUC</span>
                    <span style={{ float: 'right', fontWeight: 'bold' }}>
                      {metrics.lightgbm_auc.toFixed(4)}
                    </span>
                  </div>
                  <Progress
                    percent={metrics.lightgbm_auc * 100}
                    strokeColor="#1890ff"
                    showInfo={false}
                  />
                </div>

                <div style={{ marginBottom: 16 }}>
                  <div style={{ marginBottom: 8 }}>
                    <span>XGBoost AUC</span>
                    <span style={{ float: 'right', fontWeight: 'bold' }}>
                      {metrics.xgboost_auc.toFixed(4)}
                    </span>
                  </div>
                  <Progress
                    percent={metrics.xgboost_auc * 100}
                    strokeColor="#52c41a"
                    showInfo={false}
                  />
                </div>

                <div style={{ marginBottom: 16 }}>
                  <div style={{ marginBottom: 8 }}>
                    <span>评分卡 AUC</span>
                    <span style={{ float: 'right', fontWeight: 'bold' }}>
                      {metrics.scorecard_auc.toFixed(4)}
                    </span>
                  </div>
                  <Progress
                    percent={metrics.scorecard_auc * 100}
                    strokeColor="#faad14"
                    showInfo={false}
                  />
                </div>

                <div style={{ padding: '16px', background: '#f5f5f5', borderRadius: 4 }}>
                  <Row gutter={16}>
                    <Col span={8}>
                      <div style={{ textAlign: 'center' }}>
                        <div style={{ color: '#666', fontSize: 12 }}>总样本数</div>
                        <div style={{ fontSize: 20, fontWeight: 'bold', marginTop: 4 }}>
                          {metrics.total_samples.toLocaleString()}
                        </div>
                      </div>
                    </Col>
                    <Col span={8}>
                      <div style={{ textAlign: 'center' }}>
                        <div style={{ color: '#666', fontSize: 12 }}>特征数</div>
                        <div style={{ fontSize: 20, fontWeight: 'bold', marginTop: 4 }}>
                          {metrics.n_features}
                        </div>
                      </div>
                    </Col>
                    <Col span={8}>
                      <div style={{ textAlign: 'center' }}>
                        <div style={{ color: '#666', fontSize: 12 }}>历史违约率</div>
                        <div style={{ fontSize: 20, fontWeight: 'bold', marginTop: 4, color: '#ff4d4f' }}>
                          {(metrics.default_rate * 100).toFixed(2)}%
                        </div>
                      </div>
                    </Col>
                  </Row>
                </div>
              </div>
            )}
          </Card>
        </Col>

        <Col xs={24} lg={12}>
          <Card title="今日申请趋势">
            <ReactECharts option={trendOption} style={{ height: 300 }} />
          </Card>
        </Col>
      </Row>

      <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
        <Col xs={24} lg={12}>
          <Card title="风险等级分布">
            <ReactECharts option={riskAlertOption} style={{ height: 300 }} />
          </Card>
        </Col>

        <Col xs={24} lg={12}>
          <Card title="近期申请记录">
            <Table
              dataSource={recentApplications}
              columns={columns}
              pagination={false}
              size="small"
            />
          </Card>
        </Col>
      </Row>
    </div>
  );
};

export default Dashboard;
