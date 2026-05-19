# 数据清洗指南

## 缺失值处理

### 检查缺失值
```python
import pandas as pd
df.isnull().sum()
```

### 处理策略
1. 删除：缺失比例 > 50%
2. 填充：均值/中位数/众数
3. 插值：时间序列数据

## 异常值检测

### 方法
1. IQR 方法
2. Z-score 方法
3. 可视化：箱线图

## 类型转换

### 常见转换
```python
df['date'] = pd.to_datetime(df['date'])
df['category'] = df['category'].astype('category')
```
