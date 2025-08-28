
# API模型使用说明

## 模型信息
- 股票代码: AAPL
- 模型类型: LSTM
- 序列长度: 60天
- 训练数据: 730条记录 (2022-11-10 到 2025-08-27)

## 模型性能
- 准确率 (误差≤8%): 100.00%
- MAE: 2.4472
- RMSE: 3.0052
- R²: 0.4849

## 使用方法
1. 启动API服务器: python app.py
2. 测试API功能: python test_api.py
3. API将自动加载这些模型文件进行预测

## 文件说明
- lstm_model.pth: 完整的LSTM模型
- scaler.pkl: 数据标准化器
- model_metadata.json: 模型元数据信息
