import { useState, useEffect } from 'react';
import { Card, Table, Tag, Button, Space, DatePicker, Select, Input, Row, Col, Statistic, Divider, Modal, message } from 'antd';
import {
  DownloadOutlined,
  EyeOutlined,
  FileTextOutlined,
  CheckCircleOutlined,
  CloseCircleOutlined,
  ClockCircleOutlined,
  CheckOutlined,
  StopOutlined,
} from '@ant-design/icons';
import type { ColumnsType } from 'antd/es/table';
import dayjs from 'dayjs';
import { getRecords, getStatistics, getRecordDetail, reviewRecord } from '../services/api';

const { RangePicker } = DatePicker;

interface ReportRecord {
  key: string;
  id: string;
  date: string;
  type: string;
  applicant: string;
  amount: number;
  risk: string;
  result: string;
  creditScore: number;
  modelType: string;
  rawRecord?: any;
}

const INTENT_LABELS: Record<string, string> = {
  'DEBTCONSOLIDATION': '债务合并',
  'EDUCATION': '教育',
  'HOMEIMPROVEMENT': '房屋改善',
  'MEDICAL': '医疗',
  'PERSONAL': '个人',
  'VENTURE': '创业',
};

const HOME_LABELS: Record<string, string> = {
  'RENT': '租房',
  'OWN': '自有',
  'MORTGAGE': '按揭',
  'OTHER': '其他',
};

const ReportCenter = () => {
  const [selectedDateRange, setSelectedDateRange] = useState<[dayjs.Dayjs, dayjs.Dayjs] | null>(null);
  const [selectedRisk, setSelectedRisk] = useState<string>('全部');
  const [searchText, setSearchText] = useState<string>('');
  const [loading, setLoading] = useState(false);
  const [reportData, setReportData] = useState<ReportRecord[]>([]);
  const [statistics, setStatistics] = useState<any>(null);
  const [detailVisible, setDetailVisible] = useState(false);
  const [currentRecord, setCurrentRecord] = useState<any>(null);
  const [reviewComment, setReviewComment] = useState<string>('');

  useEffect(() => {
    loadData();
  }, []);

  const loadData = async () => {
    setLoading(true);
    try {
      const [records, stats] = await Promise.all([
        getRecords({ limit: 100 }),
        getStatistics(),
      ]);

      const formatted = records.map((record: any, index: number) => ({
        key: index.toString(),
        id: record.id,
        date: new Date(record.timestamp).toLocaleString('zh-CN'),
        type: INTENT_LABELS[record.application.loan_intent] || record.application.loan_intent || '个人贷款',
        applicant: `用户${index + 1}`,
        amount: record.application.loan_amnt,
        risk: record.risk_level,
        result: record.review_status || getStatusFromRisk(record.risk_level),
        creditScore: record.credit_score,
        modelType: record.model_type || 'LightGBM',
        rawRecord: record,
      }));

      setReportData(formatted);
      setStatistics(stats);
    } catch (error) {
      console.error('加载数据失败:', error);
      message.error('加载数据失败');
    } finally {
      setLoading(false);
    }
  };

  const getStatusFromRisk = (risk: string) => {
    if (risk === '极高风险') return '已拒绝';
    if (['高风险', '中等风险'].includes(risk)) return '待审核';
    return '已批准';
  };

  const totalReports = reportData.length;
  const approvedCount = statistics?.approved_count || 0;
  const rejectedCount = statistics?.rejected_count || 0;
  const pendingCount = statistics?.pending_count || 0;

  const columns: ColumnsType<ReportRecord> = [
    {
      title: '申请编号',
      dataIndex: 'id',
      key: 'id',
      fixed: 'left',
      width: 150,
    },
    {
      title: '申请时间',
      dataIndex: 'date',
      key: 'date',
      width: 150,
      sorter: (a, b) => new Date(a.date).getTime() - new Date(b.date).getTime(),
    },
    {
      title: '贷款类型',
      dataIndex: 'type',
      key: 'type',
      width: 120,
      filters: [
        { text: '债务合并', value: '债务合并' },
        { text: '教育', value: '教育' },
        { text: '房屋改善', value: '房屋改善' },
        { text: '医疗', value: '医疗' },
        { text: '个人', value: '个人' },
        { text: '创业', value: '创业' },
      ],
      onFilter: (value, record) => record.type === value,
    },
    {
      title: '申请人',
      dataIndex: 'applicant',
      key: 'applicant',
      width: 100,
    },
    {
      title: '贷款金额',
      dataIndex: 'amount',
      key: 'amount',
      width: 120,
      render: (amount: number) => `¥${amount.toLocaleString()}`,
      sorter: (a, b) => a.amount - b.amount,
    },
    {
      title: '信用评分',
      dataIndex: 'creditScore',
      key: 'creditScore',
      width: 100,
      sorter: (a, b) => a.creditScore - b.creditScore,
    },
    {
      title: '模型',
      dataIndex: 'modelType',
      key: 'modelType',
      width: 100,
      filters: [
        { text: 'LightGBM', value: 'LightGBM' },
        { text: 'XGBoost', value: 'XGBoost' },
      ],
      onFilter: (value, record) => record.modelType === value,
    },
    {
      title: '风险等级',
      dataIndex: 'risk',
      key: 'risk',
      width: 120,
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
      filters: [
        { text: '低风险', value: '低风险' },
        { text: '中低风险', value: '中低风险' },
        { text: '中等风险', value: '中等风险' },
        { text: '高风险', value: '高风险' },
        { text: '极高风险', value: '极高风险' },
      ],
      onFilter: (value, record) => record.risk === value,
    },
    {
      title: '审核结果',
      dataIndex: 'result',
      key: 'result',
      width: 100,
      render: (result: string) => {
        const config: Record<string, { color: string; icon: React.ReactNode }> = {
          '已批准': { color: 'success', icon: <CheckCircleOutlined /> },
          '已拒绝': { color: 'error', icon: <CloseCircleOutlined /> },
          '待审核': { color: 'processing', icon: <ClockCircleOutlined /> },
        };
        return (
          <Tag icon={config[result].icon} color={config[result].color}>
            {result}
          </Tag>
        );
      },
      filters: [
        { text: '已批准', value: '已批准' },
        { text: '已拒绝', value: '已拒绝' },
        { text: '待审核', value: '待审核' },
      ],
      onFilter: (value, record) => record.result === value,
    },
    {
      title: '操作',
      key: 'action',
      fixed: 'right',
      width: 280,
      render: (_, record: any) => (
        <Space size="small">
          <Button
            type="link"
            size="small"
            icon={<EyeOutlined />}
            onClick={() => handleViewDetail(record.id)}
          >
            查看
          </Button>
          {record.result === '待审核' && (
            <>
              <Button
                type="link"
                size="small"
                style={{ color: '#52c41a' }}
                icon={<CheckOutlined />}
                onClick={() => handleReview(record, '已批准')}
              >
                批准
              </Button>
              <Button
                type="link"
                size="small"
                danger
                icon={<StopOutlined />}
                onClick={() => handleReview(record, '已拒绝')}
              >
                拒绝
              </Button>
            </>
          )}
          <Button
            type="link"
            size="small"
            icon={<DownloadOutlined />}
            onClick={() => handleDownload(record.id)}
          >
            下载
          </Button>
        </Space>
      ),
    },
  ];

  const handleViewDetail = async (id: string) => {
    try {
      const detail = await getRecordDetail(id);
      setCurrentRecord(detail);
      setDetailVisible(true);
    } catch (error) {
      message.error('加载详情失败');
    }
  };

  const handleReview = (record: any, status: string) => {
    Modal.confirm({
      title: `确认${status}`,
      content: (
        <div>
          <p><strong>申请编号：</strong>{record.id}</p>
          <p><strong>贷款金额：</strong>¥{record.amount.toLocaleString()}</p>
          <p><strong>风险等级：</strong>{record.risk}</p>
          <p><strong>信用评分：</strong>{record.creditScore}</p>
          <div style={{ marginTop: 16 }}>
            <label>审核意见（可选）：</label>
            <Input.TextArea
              rows={3}
              placeholder="请输入审核意见"
              onChange={(e) => setReviewComment(e.target.value)}
              style={{ marginTop: 8 }}
            />
          </div>
        </div>
      ),
      okText: '确认',
      cancelText: '取消',
      width: 500,
      onOk: async () => {
        try {
          await reviewRecord(record.id, status, '系统管理员', reviewComment);
          message.success(`${status}成功`);
          setReviewComment('');
          await loadData();
        } catch (error) {
          message.error(`审核失败: ${error}`);
        }
      },
      onCancel: () => {
        setReviewComment('');
      },
    });
  };

  const handleDownload = (id: string) => {
    const record = reportData.find((r) => r.id === id);
    if (!record) return;

    const data = JSON.stringify(record, null, 2);
    const blob = new Blob([data], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `report_${id}.json`;
    a.click();
    URL.revokeObjectURL(url);
    message.success('报告下载成功');
  };

  const handleBatchExport = () => {
    const headers = ['申请编号', '时间', '类型', '金额', '信用评分', '模型', '风险等级', '审核结果'];
    const csvData = reportData.map((r) => [
      r.id,
      r.date,
      r.type,
      r.amount,
      r.creditScore,
      r.modelType,
      r.risk,
      r.result,
    ]);

    const csvContent = [
      headers.join(','),
      ...csvData.map((row) => row.join(',')),
    ].join('\n');

    const blob = new Blob(['﻿' + csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `批量报告_${new Date().toISOString().split('T')[0]}.csv`;
    a.click();
    URL.revokeObjectURL(url);
    message.success(`成功导出 ${reportData.length} 条记录`);
  };

  return (
    <div>
      <Row gutter={[16, 16]} style={{ marginBottom: 24 }}>
        <Col xs={24} sm={12} lg={6}>
          <Card>
            <Statistic
              title="总报告数"
              value={totalReports}
              prefix={<FileTextOutlined />}
              valueStyle={{ color: '#1890ff' }}
            />
          </Card>
        </Col>
        <Col xs={24} sm={12} lg={6}>
          <Card>
            <Statistic
              title="已批准"
              value={approvedCount}
              prefix={<CheckCircleOutlined />}
              valueStyle={{ color: '#52c41a' }}
              suffix={`/ ${totalReports}`}
            />
          </Card>
        </Col>
        <Col xs={24} sm={12} lg={6}>
          <Card>
            <Statistic
              title="已拒绝"
              value={rejectedCount}
              prefix={<CloseCircleOutlined />}
              valueStyle={{ color: '#ff4d4f' }}
              suffix={`/ ${totalReports}`}
            />
          </Card>
        </Col>
        <Col xs={24} sm={12} lg={6}>
          <Card>
            <Statistic
              title="待审核"
              value={pendingCount}
              prefix={<ClockCircleOutlined />}
              valueStyle={{ color: '#faad14' }}
              suffix={`/ ${totalReports}`}
            />
          </Card>
        </Col>
      </Row>

      <Card
        title={
          <Space>
            <FileTextOutlined />
            <span>风险评估报告</span>
          </Space>
        }
        extra={
          <Button type="primary" icon={<DownloadOutlined />} onClick={handleBatchExport}>
            批量导出
          </Button>
        }
      >
        <Space style={{ marginBottom: 16 }} wrap>
          <RangePicker
            placeholder={['开始日期', '结束日期']}
            value={selectedDateRange}
            onChange={(dates) => setSelectedDateRange(dates as [dayjs.Dayjs, dayjs.Dayjs] | null)}
          />
          <Select
            style={{ width: 150 }}
            placeholder="风险等级"
            value={selectedRisk}
            onChange={setSelectedRisk}
            options={[
              { value: '全部', label: '全部风险等级' },
              { value: '低风险', label: '低风险' },
              { value: '中低风险', label: '中低风险' },
              { value: '中等风险', label: '中等风险' },
              { value: '高风险', label: '高风险' },
              { value: '极高风险', label: '极高风险' },
            ]}
          />
          <Input.Search
            placeholder="搜索申请编号"
            allowClear
            style={{ width: 250 }}
            value={searchText}
            onChange={(e) => setSearchText(e.target.value)}
            onSearch={(value) => console.log('搜索:', value)}
          />
        </Space>

        <Divider style={{ margin: '16px 0' }} />

        <Table
          columns={columns}
          dataSource={reportData}
          loading={loading}
          scroll={{ x: 1400 }}
          pagination={{
            pageSize: 10,
            showSizeChanger: true,
            showQuickJumper: true,
            showTotal: (total) => `共 ${total} 条记录`,
          }}
        />
      </Card>

      <Modal
        title="评估报告详情"
        open={detailVisible}
        onCancel={() => setDetailVisible(false)}
        footer={null}
        width={800}
      >
        {currentRecord && (
          <div>
            <h3>基本信息</h3>
            <p><strong>申请编号：</strong>{currentRecord.id}</p>
            <p><strong>申请时间：</strong>{new Date(currentRecord.timestamp).toLocaleString('zh-CN')}</p>
            <p><strong>风险等级：</strong>
              <Tag color={
                currentRecord.risk_level === '低风险' ? 'green' :
                currentRecord.risk_level === '极高风险' ? 'red' : 'orange'
              }>{currentRecord.risk_level}</Tag>
            </p>
            <Divider />
            <h3>评估结果</h3>
            <p><strong>违约概率：</strong>{(currentRecord.default_probability * 100).toFixed(2)}%</p>
            <p><strong>信用评分：</strong>{currentRecord.credit_score}</p>
            <p><strong>模型类型：</strong>{currentRecord.model_type || 'LightGBM'}</p>
            <Divider />
            <h3>申请信息</h3>
            <Row gutter={[16, 8]}>
              <Col span={12}><strong>贷款金额：</strong>¥{currentRecord.application.loan_amnt?.toLocaleString()}</Col>
              <Col span={12}><strong>利率：</strong>{currentRecord.application.loan_int_rate}%</Col>
              <Col span={12}><strong>年收入：</strong>¥{currentRecord.application.person_income?.toLocaleString()}</Col>
              <Col span={12}><strong>信用等级：</strong>{currentRecord.application.loan_grade}</Col>
              <Col span={12}><strong>年龄：</strong>{currentRecord.application.person_age}岁</Col>
              <Col span={12}><strong>工作年限：</strong>{currentRecord.application.person_emp_length}年</Col>
              <Col span={12}><strong>贷款目的：</strong>{INTENT_LABELS[currentRecord.application.loan_intent] || currentRecord.application.loan_intent}</Col>
              <Col span={12}><strong>房产状况：</strong>{HOME_LABELS[currentRecord.application.person_home_ownership] || currentRecord.application.person_home_ownership}</Col>
              <Col span={12}><strong>信用历史：</strong>{currentRecord.application.cb_person_cred_hist_length}年</Col>
              <Col span={12}><strong>历史违约：</strong>{currentRecord.application.cb_person_default_on_file === 'Y' ? '是' : '否'}</Col>
            </Row>
          </div>
        )}
      </Modal>
    </div>
  );
};

export default ReportCenter;
