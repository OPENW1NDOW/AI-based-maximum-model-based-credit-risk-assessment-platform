# 风险预测测试用例 — Credit Risk Dataset

## 测试用例1：低风险客户（优质客户）

```
年龄: 45
年收入: $120,000
房产状况: OWN（自有）
工作年限: 15年
贷款目的: HOMEIMPROVEMENT（房屋改善）
信用等级: A
贷款金额: $20,000
利率: 6.5%
贷款占收入比: 0.17
历史违约: N（否）
信用历史年限: 20年
```
**预期结果**: 违约概率 < 15%，风险等级：低风险，信用评分 > 700

---

## 测试用例2：中等风险客户

```
年龄: 35
年收入: $65,000
房产状况: RENT（租房）
工作年限: 8年
贷款目的: DEBTCONSOLIDATION（债务合并）
信用等级: B
贷款金额: $15,000
利率: 10.5%
贷款占收入比: 0.23
历史违约: N（否）
信用历史年限: 8年
```
**预期结果**: 违约概率 15-25%，风险等级：中等风险/中低风险，信用评分 550-700

---

## 测试用例3：高风险客户

```
年龄: 22
年收入: $28,000
房产状况: RENT（租房）
工作年限: 1年
贷款目的: PERSONAL（个人）
信用等级: F
贷款金额: $25,000
利率: 20.0%
贷款占收入比: 0.89
历史违约: Y（是）
信用历史年限: 2年
```
**预期结果**: 违约概率 > 40%，风险等级：高风险/极高风险，信用评分 < 500

---

## 测试用例4：教育贷款客户

```
年龄: 25
年收入: $35,000
房产状况: RENT（租房）
工作年限: 3年
贷款目的: EDUCATION（教育）
信用等级: C
贷款金额: $18,000
利率: 9.0%
贷款占收入比: 0.51
历史违约: N（否）
信用历史年限: 6年
```
**预期结果**: 违约概率 25-40%，风险等级：中等风险

---

## 测试用例5：创业贷款客户

```
年龄: 38
年收入: $90,000
房产状况: MORTGAGE（按揭）
工作年限: 12年
贷款目的: VENTURE（创业）
信用等级: B
贷款金额: $35,000
利率: 8.5%
贷款占收入比: 0.39
历史违约: N（否）
信用历史年限: 15年
```
**预期结果**: 违约概率 15-25%，风险等级：中低风险/中等风险

---

## 测试用例6：极高风险客户

```
年龄: 19
年收入: $18,000
房产状况: OTHER（其他）
工作年限: 0年
贷款目的: PERSONAL（个人）
信用等级: G
贷款金额: $30,000
利率: 25.0%
贷款占收入比: 1.67
历史违约: Y（是）
信用历史年限: 1年
```
**预期结果**: 违约概率 > 55%，风险等级：极高风险，信用评分 300-400

---

## 快速测试数据（JSON格式）

### 低风险
```json
{"person_age":45,"person_income":120000,"person_home_ownership":"OWN","person_emp_length":15,"loan_intent":"HOMEIMPROVEMENT","loan_grade":"A","loan_amnt":20000,"loan_int_rate":6.5,"loan_percent_income":0.17,"cb_person_default_on_file":"N","cb_person_cred_hist_length":20}
```

### 中等风险
```json
{"person_age":35,"person_income":65000,"person_home_ownership":"RENT","person_emp_length":8,"loan_intent":"DEBTCONSOLIDATION","loan_grade":"B","loan_amnt":15000,"loan_int_rate":10.5,"loan_percent_income":0.23,"cb_person_default_on_file":"N","cb_person_cred_hist_length":8}
```

### 高风险
```json
{"person_age":22,"person_income":28000,"person_home_ownership":"RENT","person_emp_length":1,"loan_intent":"PERSONAL","loan_grade":"F","loan_amnt":25000,"loan_int_rate":20.0,"loan_percent_income":0.89,"cb_person_default_on_file":"Y","cb_person_cred_hist_length":2}
```

### 极高风险
```json
{"person_age":19,"person_income":18000,"person_home_ownership":"OTHER","person_emp_length":0,"loan_intent":"PERSONAL","loan_grade":"G","loan_amnt":30000,"loan_int_rate":25.0,"loan_percent_income":1.67,"cb_person_default_on_file":"Y","cb_person_cred_hist_length":1}
```

## 测试建议

1. **逐个测试**: 从低风险到极高风险依次提交，观察违约概率和信用评分的变化趋势
2. **对比测试**: 修改单个字段（如信用等级从A→G）观察预测结果变化
3. **极端值测试**: 输入极限值（年龄18/100、收入0、利率0/30）验证系统稳定性
4. **AI解释**: 查看通义千问生成的风险分析报告是否合理、是否引用正确的字段
5. **评分范围验证**: 确认信用评分始终在300-850之间

## 关键字段说明

- **person_age**: 年龄，18-100岁，30-50岁为职业稳定期
- **person_income**: 年收入，直接影响还款能力评估
- **person_home_ownership**: 房产状况，OWN风险最低，OTHER风险最高
- **person_emp_length**: 工作年限，>5年较稳定，<2年风险较高
- **loan_intent**: 贷款目的，6类（DEBTCONSOLIDATION/EDUCATION/HOMEIMPROVEMENT/MEDICAL/PERSONAL/VENTURE）
- **loan_grade**: 信用等级A-G，A最好G最差
- **loan_amnt**: 贷款金额
- **loan_int_rate**: 利率(%)，范围0-30，等级越低利率越高
- **loan_percent_income**: 贷款金额/年收入，>0.4表示还款压力大
- **cb_person_default_on_file**: 历史违约记录(Y/N)，Y表示有违约历史
- **cb_person_cred_hist_length**: 信用历史年限，<3年信用依据不足
