# 分析模板

## 描述性统计
```python
df.describe()
df.info()
```

## 分布分析
```python
df.hist(figsize=(12, 8))
```

## 相关性分析
```python
import seaborn as sns
sns.heatmap(df.corr(), annot=True)
```
