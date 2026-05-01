import { useState } from 'react';
import {
  Form,
  InputNumber,
  Select,
  Button,
  Card,
  Row,
  Col,
  message,
  Spin,
  Tag,
  Divider,
  Descriptions,
} from 'antd';
import { predictDefault, explainRisk } from '../services/api';
import type {
  LoanApplication,
  DefaultPredictionResponse,
  RiskExplanationResponse,
} from '../types';
import ReactMarkdown from 'react-markdown';

const { Option } = Select;

const PredictionForm = () => {
  const [form] = Form.useForm();
  const [loading, setLoading] = useState(false);
  const [defaultResult, setDefaultResult] = useState<DefaultPredictionResponse | null>(null);
  const [explanation, setExplanation] = useState<RiskExplanationResponse | null>(null);

  const handleSubmit = async (values: LoanApplication) => {
    setLoading(true);
    setDefaultResult(null);
    setExplanation(null);

    try {
      const defaultPred = await predictDefault(values);
      setDefaultResult(defaultPred);

      const riskExp = await explainRisk(values, defaultPred);
      setExplanation(riskExp);

      message.success('风险评估完成！');
    } catch (error: any) {
      console.error('详细错误:', error.response?.data);
      let errorMsg = error.message;
      if (error.response?.data?.detail) {
        if (Array.isArray(error.response.data.detail)) {
          errorMsg = error.response.data.detail
            .map((e: any) => `${e.loc.join('.')}: ${e.msg}`)
            .join(', ');
        } else {
          errorMsg = error.response.data.detail;
        }
      }
      message.error(`评估失败: ${errorMsg}`);
    } finally {
      setLoading(false);
    }
  };

  const getRiskLevelColor = (level: string) => {
    const colors: Record<string, string> = {
      '低风险': 'green',
      '中低风险': 'blue',
      '中等风险': 'orange',
      '高风险': 'red',
      '极高风险': 'red',
      '未知': 'default',
    };
    return colors[level] || 'default';
  };

  return (
    <div>
      <Row gutter={[16, 16]}>
        <Col xs={24} lg={12}>
          <Card title="贷款申请信息" bordered={false}>
            <Form
              form={form}
              layout="vertical"
              onFinish={handleSubmit}
              initialValues={{
                person_age: 35,
                person_income: 65000,
                person_home_ownership: 'RENT',
                person_emp_length: 8,
                loan_intent: 'DEBTCONSOLIDATION',
                loan_grade: 'B',
                loan_amnt: 15000,
                loan_int_rate: 10.5,
                loan_percent_income: 0.23,
                cb_person_default_on_file: 'N',
                cb_person_cred_hist_length: 8,
              }}
            >
              <Row gutter={16}>
                <Col span={12}>
                  <Form.Item
                    label="年龄"
                    name="person_age"
                    rules={[{ required: true, message: '请输入年龄' }]}
                  >
                    <InputNumber style={{ width: '100%' }} min={18} max={100} suffix="岁" />
                  </Form.Item>
                </Col>
                <Col span={12}>
                  <Form.Item
                    label="年收入"
                    name="person_income"
                    rules={[{ required: true, message: '请输入年收入' }]}
                  >
                    <InputNumber style={{ width: '100%' }} min={0} prefix="$" step={1000} />
                  </Form.Item>
                </Col>
              </Row>

              <Row gutter={16}>
                <Col span={12}>
                  <Form.Item
                    label="房产状况"
                    name="person_home_ownership"
                    rules={[{ required: true }]}
                  >
                    <Select>
                      <Option value="RENT">租房</Option>
                      <Option value="OWN">自有</Option>
                      <Option value="MORTGAGE">按揭</Option>
                      <Option value="OTHER">其他</Option>
                    </Select>
                  </Form.Item>
                </Col>
                <Col span={12}>
                  <Form.Item
                    label="工作年限"
                    name="person_emp_length"
                    rules={[{ required: true, message: '请输入工作年限' }]}
                  >
                    <InputNumber style={{ width: '100%' }} min={0} max={60} suffix="年" />
                  </Form.Item>
                </Col>
              </Row>

              <Row gutter={16}>
                <Col span={12}>
                  <Form.Item
                    label="贷款目的"
                    name="loan_intent"
                    rules={[{ required: true }]}
                  >
                    <Select>
                      <Option value="DEBTCONSOLIDATION">债务合并</Option>
                      <Option value="EDUCATION">教育</Option>
                      <Option value="HOMEIMPROVEMENT">房屋改善</Option>
                      <Option value="MEDICAL">医疗</Option>
                      <Option value="PERSONAL">个人</Option>
                      <Option value="VENTURE">创业</Option>
                    </Select>
                  </Form.Item>
                </Col>
                <Col span={12}>
                  <Form.Item
                    label="信用等级"
                    name="loan_grade"
                    rules={[{ required: true }]}
                  >
                    <Select>
                      {['A', 'B', 'C', 'D', 'E', 'F', 'G'].map((g) => (
                        <Option key={g} value={g}>{g}</Option>
                      ))}
                    </Select>
                  </Form.Item>
                </Col>
              </Row>

              <Row gutter={16}>
                <Col span={12}>
                  <Form.Item
                    label="贷款金额"
                    name="loan_amnt"
                    rules={[{ required: true, message: '请输入贷款金额' }]}
                  >
                    <InputNumber style={{ width: '100%' }} min={0} prefix="$" step={500} />
                  </Form.Item>
                </Col>
                <Col span={12}>
                  <Form.Item
                    label="利率(%)"
                    name="loan_int_rate"
                    rules={[{ required: true }]}
                  >
                    <InputNumber
                      style={{ width: '100%' }}
                      min={0}
                      max={30}
                      step={0.1}
                      suffix="%"
                    />
                  </Form.Item>
                </Col>
              </Row>

              <Row gutter={16}>
                <Col span={12}>
                  <Form.Item
                    label="贷款占收入比"
                    name="loan_percent_income"
                    rules={[{ required: true }]}
                  >
                    <InputNumber
                      style={{ width: '100%' }}
                      min={0}
                      max={3}
                      step={0.01}
                    />
                  </Form.Item>
                </Col>
                <Col span={12}>
                  <Form.Item
                    label="历史违约"
                    name="cb_person_default_on_file"
                    rules={[{ required: true }]}
                  >
                    <Select>
                      <Option value="N">否</Option>
                      <Option value="Y">是</Option>
                    </Select>
                  </Form.Item>
                </Col>
              </Row>

              <Row gutter={16}>
                <Col span={12}>
                  <Form.Item
                    label="信用历史年限"
                    name="cb_person_cred_hist_length"
                    rules={[{ required: true }]}
                  >
                    <InputNumber style={{ width: '100%' }} min={0} max={60} suffix="年" />
                  </Form.Item>
                </Col>
              </Row>

              <Form.Item>
                <Button type="primary" htmlType="submit" loading={loading} block size="large">
                  开始风险评估
                </Button>
              </Form.Item>
            </Form>
          </Card>
        </Col>

        <Col xs={24} lg={12}>
          {loading && (
            <Card>
              <Spin tip="正在进行风险评估..." size="large">
                <div style={{ height: 200 }} />
              </Spin>
            </Card>
          )}

          {!loading && defaultResult && (
            <>
              <Card title="评估结果" style={{ marginBottom: 16 }}>
                <Row gutter={[16, 16]}>
                  <Col span={12}>
                    <div style={{ textAlign: 'center' }}>
                      <div style={{ fontSize: 14, color: '#666', marginBottom: 8 }}>
                        违约概率
                      </div>
                      <div style={{ fontSize: 32, fontWeight: 'bold', color: '#ff4d4f' }}>
                        {(defaultResult.default_probability * 100).toFixed(2)}%
                      </div>
                    </div>
                  </Col>
                  <Col span={12}>
                    <div style={{ textAlign: 'center' }}>
                      <div style={{ fontSize: 14, color: '#666', marginBottom: 8 }}>
                        信用评分
                      </div>
                      <div style={{ fontSize: 32, fontWeight: 'bold', color: '#1890ff' }}>
                        {defaultResult.credit_score}
                      </div>
                      <div style={{ fontSize: 12, color: '#999' }}>范围 300-850</div>
                    </div>
                  </Col>
                </Row>

                <Divider />

                <div style={{ textAlign: 'center' }}>
                  <div style={{ marginBottom: 8 }}>风险等级</div>
                  <Tag
                    color={getRiskLevelColor(defaultResult.risk_level)}
                    style={{ fontSize: 16, padding: '8px 16px' }}
                  >
                    {defaultResult.risk_level}
                  </Tag>
                </div>

                <Divider />

                <Descriptions column={2} size="small" bordered>
                  <Descriptions.Item label="模型类型">
                    <Tag color="blue">{defaultResult.model_type}</Tag>
                  </Descriptions.Item>
                  <Descriptions.Item label="模型AUC">
                    {defaultResult.model_auc.toFixed(4)}
                  </Descriptions.Item>
                </Descriptions>
              </Card>

              {explanation && (
                <Card title={`AI风险分析报告 (${explanation.generated_by})`}>
                  <div
                    style={{
                      whiteSpace: 'pre-wrap',
                      wordBreak: 'break-word',
                      lineHeight: '1.8',
                      fontSize: '14px',
                    }}
                  >
                    <ReactMarkdown
                      components={{
                        h1: ({ ...props }) => (
                          <h1 style={{ fontSize: '20px', marginTop: '16px', marginBottom: '8px', fontWeight: 600 }} {...props} />
                        ),
                        h2: ({ ...props }) => (
                          <h2 style={{ fontSize: '18px', marginTop: '14px', marginBottom: '8px', fontWeight: 600 }} {...props} />
                        ),
                        h3: ({ ...props }) => (
                          <h3 style={{ fontSize: '16px', marginTop: '12px', marginBottom: '6px', fontWeight: 600 }} {...props} />
                        ),
                        p: ({ ...props }) => (
                          <p style={{ marginBottom: '12px', color: 'rgba(0, 0, 0, 0.85)' }} {...props} />
                        ),
                        ul: ({ ...props }) => (
                          <ul style={{ marginLeft: '20px', marginBottom: '12px', paddingLeft: '20px' }} {...props} />
                        ),
                        li: ({ ...props }) => (
                          <li style={{ marginBottom: '6px', color: 'rgba(0, 0, 0, 0.85)' }} {...props} />
                        ),
                        strong: ({ ...props }) => (
                          <strong style={{ fontWeight: 600, color: '#1890ff' }} {...props} />
                        ),
                      }}
                    >
                      {explanation.explanation}
                    </ReactMarkdown>
                  </div>
                </Card>
              )}
            </>
          )}
        </Col>
      </Row>
    </div>
  );
};

export default PredictionForm;
