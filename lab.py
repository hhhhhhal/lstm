import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import requests
from datetime import datetime, timedelta
import warnings
import time
import os
import pickle
import json

warnings.filterwarnings('ignore')

# 设置随机种子确保结果可复现
np.random.seed(42)
torch.manual_seed(42)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用于正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用于正常显示负号


class AlternativeStockDataProcessor:
    """改进的股票数据处理类 - 支持多种数据获取方式"""

    def __init__(self, symbol='AAPL', period='2y'):
        self.symbol = symbol
        self.period = period
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.data = None

    def method1_alpha_vantage(self, api_key=None):
        """方法1: 使用Alpha Vantage API"""
        print("=== 尝试使用Alpha Vantage API ===")

        if not api_key:
            print("提示: 可以免费注册Alpha Vantage API密钥")
            print("访问: https://www.alphavantage.co/support/#api-key")
            return False

        try:
            url = f"https://www.alphavantage.co/query"
            params = {
                'function': 'TIME_SERIES_DAILY',
                'symbol': self.symbol,
                'outputsize': 'full',
                'apikey': api_key
            }

            response = requests.get(url, params=params, timeout=30)
            data = response.json()

            if 'Time Series (Daily)' in data:
                time_series = data['Time Series (Daily)']

                df_data = []
                for date, values in time_series.items():
                    df_data.append({
                        'Date': date,
                        'Open': float(values['1. open']),
                        'High': float(values['2. high']),
                        'Low': float(values['3. low']),
                        'Close': float(values['4. close']),
                        'Volume': int(values['5. volume'])
                    })

                self.data = pd.DataFrame(df_data)
                self.data['Date'] = pd.to_datetime(self.data['Date'])
                self.data = self.data.set_index('Date').sort_index()

                # 根据period筛选数据
                days_map = {'1y': 365, '2y': 730, '3y': 1095, '6mo': 180}
                days = days_map.get(self.period, 730)
                cutoff_date = datetime.now() - timedelta(days=days)
                self.data = self.data[self.data.index >= cutoff_date]

                print(f"✅ Alpha Vantage成功获取数据，共 {len(self.data)} 条记录")
                self.data.to_csv(f"{self.symbol}_alphavantage_data.csv")
                return True
            else:
                print(f"❌ API返回错误: {data.get('Note', data)}")
                return False

        except Exception as e:
            print(f"❌ Alpha Vantage API调用失败: {e}")
            return False

    def method2_yahoo_fin(self):
        """方法2: 使用yahoo-fin库"""
        print("=== 尝试使用yahoo-fin库 ===")

        try:
            import yahoo_fin.stock_info as si

            days_map = {'1y': 365, '2y': 730, '3y': 1095, '6mo': 180}
            days = days_map.get(self.period, 730)

            start_date = (datetime.now() - timedelta(days=days)).strftime('%m/%d/%Y')
            end_date = datetime.now().strftime('%m/%d/%Y')

            self.data = si.get_data(self.symbol, start_date=start_date, end_date=end_date)
            self.data.columns = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume', 'Ticker']
            self.data = self.data[['Open', 'High', 'Low', 'Close', 'Volume']]

            print(f"✅ yahoo-fin成功获取数据，共 {len(self.data)} 条记录")
            self.data.to_csv(f"{self.symbol}_yahoo_fin_data.csv")
            return True

        except ImportError:
            print("❌ 需要安装yahoo-fin库: pip install yahoo-fin")
            return False
        except Exception as e:
            print(f"❌ yahoo-fin调用失败: {e}")
            return False

    def method3_load_local_csv(self, csv_file_path=None):
        """方法3: 从本地CSV文件加载数据"""
        print("=== 尝试从本地CSV文件加载数据 ===")

        if not csv_file_path:
            possible_files = [
                f"{self.symbol}_stock_data.csv",
                f"{self.symbol.lower()}_data.csv",
                f"{self.symbol}_alphavantage_data.csv",
                f"{self.symbol}_yahoo_fin_data.csv",
                f"{self.symbol}_simulated_premium_data.csv",
                "stock_data.csv",
                "simulated_stock_data.csv"
            ]

            for file in possible_files:
                if os.path.exists(file):
                    csv_file_path = file
                    print(f"发现本地数据文件: {file}")
                    break

        if not csv_file_path or not os.path.exists(csv_file_path):
            print("❌ 未找到本地CSV数据文件")
            return False

        try:
            self.data = pd.read_csv(csv_file_path, index_col=0, parse_dates=True)

            required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            missing_columns = [col for col in required_columns if col not in self.data.columns]

            if missing_columns:
                print(f"❌ CSV文件缺少必要列: {missing_columns}")
                return False

            print(f"✅ 成功从本地文件加载数据，共 {len(self.data)} 条记录")
            return True

        except Exception as e:
            print(f"❌ 加载本地CSV文件失败: {e}")
            return False

    def method4_improved_simulation(self):
        """方法4: 生成高质量模拟数据"""
        print("=== 生成高质量模拟股票数据 ===")

        try:
            days_map = {'1y': 365, '2y': 730, '3y': 1095, '6mo': 180}
            days = days_map.get(self.period, 730)

            # 生成工作日日期序列
            dates = pd.bdate_range(end=datetime.now(), periods=days)

            # 基于真实股票特征的参数
            stock_params = {
                'AAPL': {'initial_price': 175.0, 'volatility': 0.25, 'drift': 0.08},
                'MSFT': {'initial_price': 340.0, 'volatility': 0.22, 'drift': 0.10},
                'GOOGL': {'initial_price': 135.0, 'volatility': 0.28, 'drift': 0.07},
                'TSLA': {'initial_price': 200.0, 'volatility': 0.45, 'drift': 0.15},
                'SPY': {'initial_price': 420.0, 'volatility': 0.18, 'drift': 0.06}
            }

            params = stock_params.get(self.symbol,
                                      {'initial_price': 150.0, 'volatility': 0.25, 'drift': 0.08})

            initial_price = params['initial_price']
            annual_volatility = params['volatility']
            annual_drift = params['drift']

            # 生成几何布朗运动
            dt = 1 / 252
            daily_drift = annual_drift * dt
            daily_volatility = annual_volatility * np.sqrt(dt)

            random_shocks = np.random.normal(0, 1, days)
            log_returns = daily_drift + daily_volatility * random_shocks
            log_prices = np.log(initial_price) + np.cumsum(log_returns)
            prices = np.exp(log_prices)

            # 添加市场效应
            # 1. 长期趋势
            trend = np.linspace(0, 0.1 * (days / 365), days)
            prices = prices * (1 + trend)

            # 2. 季节性效应
            seasonal_effect = 0.02 * np.sin(2 * np.pi * np.arange(days) / 252)
            prices = prices * (1 + seasonal_effect)

            # 3. 随机市场事件
            num_events = max(2, days // 100)  # 每100天约1个事件
            for i in range(num_events):
                event_day = np.random.randint(50, days - 50)
                event_duration = np.random.randint(3, 15)
                event_magnitude = np.random.normal(0, 0.04)

                for j in range(event_duration):
                    if event_day + j < days:
                        decay_factor = np.exp(-j / 3)
                        prices[event_day + j:] *= (1 + event_magnitude * decay_factor)

            # 生成OHLCV数据
            open_prices = np.zeros(days)
            high_prices = np.zeros(days)
            low_prices = np.zeros(days)
            close_prices = prices.copy()

            for i in range(days):
                daily_range_pct = np.random.uniform(0.005, 0.025)
                daily_range = prices[i] * daily_range_pct

                if i == 0:
                    open_prices[i] = prices[i] * (1 + np.random.normal(0, 0.005))
                else:
                    gap = np.random.normal(0, 0.003)
                    open_prices[i] = close_prices[i - 1] * (1 + gap)

                high_prices[i] = max(open_prices[i], close_prices[i]) + np.random.uniform(0, daily_range)
                low_prices[i] = min(open_prices[i], close_prices[i]) - np.random.uniform(0, daily_range)

                high_prices[i] = max(high_prices[i], open_prices[i], close_prices[i])
                low_prices[i] = min(low_prices[i], open_prices[i], close_prices[i])

            # 生成交易量
            base_volume = 30000000 if self.symbol in ['AAPL', 'MSFT', 'TSLA'] else 20000000
            volume = np.random.lognormal(np.log(base_volume), 0.6, days).astype(int)

            # 创建DataFrame
            self.data = pd.DataFrame({
                'Open': open_prices,
                'High': high_prices,
                'Low': low_prices,
                'Close': close_prices,
                'Volume': volume
            }, index=dates)

            print(f"✅ 成功生成高质量模拟数据，共 {len(self.data)} 条记录")
            print(f"   价格范围: ${self.data['Close'].min():.2f} - ${self.data['Close'].max():.2f}")
            print(
                f"   年化收益率: {(self.data['Close'].iloc[-1] / self.data['Close'].iloc[0]) ** (252 / len(self.data)) - 1:.2%}")
            print(f"   年化波动率: {self.data['Close'].pct_change().std() * np.sqrt(252):.2%}")

            filename = f"{self.symbol}_simulated_premium_data.csv"
            self.data.to_csv(filename)
            print(f"   数据已保存到 {filename}")

            return True

        except Exception as e:
            print(f"❌ 生成模拟数据失败: {e}")
            return False

    def fetch_data_with_strategies(self, alpha_vantage_key=None, csv_file=None):
        """使用多种策略获取数据"""
        print("=== 开始获取股票数据 ===")

        methods = [
            ("本地缓存文件", lambda: self.method3_load_local_csv(csv_file)),
            ("yahoo-fin库", self.method2_yahoo_fin),
            ("Alpha Vantage API", lambda: self.method1_alpha_vantage(alpha_vantage_key)),
            ("高质量模拟数据", self.method4_improved_simulation)
        ]

        for i, (method_name, method_func) in enumerate(methods):
            print(f"\n--- 方法 {i + 1}: {method_name} ---")
            try:
                if method_func():
                    print(f"🎉 数据获取成功！使用方法: {method_name}")

                    # 数据质量检查
                    if len(self.data) < 100:
                        print(f"⚠️ 数据量不足（仅{len(self.data)}条），尝试下一个方法...")
                        continue

                    print(f"📊 数据质量检查:")
                    print(f"   - 记录数量: {len(self.data)}")
                    print(
                        f"   - 日期范围: {self.data.index[0].strftime('%Y-%m-%d')} 到 {self.data.index[-1].strftime('%Y-%m-%d')}")
                    print(f"   - 缺失值: {self.data.isnull().sum().sum()}")
                    print(f"   - 重复行: {self.data.duplicated().sum()}")

                    return True
                else:
                    print(f"❌ {method_name} 失败，尝试下一个方法...")
            except Exception as e:
                print(f"❌ {method_name} 出现异常: {e}")

            if i < len(methods) - 1:  # 不是最后一个方法
                print("等待2秒后尝试下一个方法...")
                time.sleep(2)

        print("\n❌ 所有数据获取方法都失败了！")
        return False

    def fetch_data(self, **kwargs):
        """主要的数据获取方法"""
        return self.fetch_data_with_strategies(**kwargs)

    def preprocess_data(self, target_column='Close', sequence_length=60):
        """预处理数据"""
        if not hasattr(self, 'data') or self.data is None:
            raise ValueError("请先调用 fetch_data() 获取数据")

        print(f"\n=== 数据预处理 ===")
        print(f"目标列: {target_column}")
        print(f"序列长度: {sequence_length}")

        # 选择目标列
        self.target_data = self.data[target_column].values.reshape(-1, 1)

        # 数据标准化
        self.scaled_data = self.scaler.fit_transform(self.target_data)

        # 创建序列数据
        X, y = [], []
        for i in range(sequence_length, len(self.scaled_data)):
            X.append(self.scaled_data[i - sequence_length:i, 0])
            y.append(self.scaled_data[i, 0])

        X, y = np.array(X), np.array(y)

        # 分割训练集和测试集 (80:20)
        split_idx = int(len(X) * 0.8)

        self.X_train = X[:split_idx]
        self.y_train = y[:split_idx]
        self.X_test = X[split_idx:]
        self.y_test = y[split_idx:]

        print(f"✅ 数据预处理完成:")
        print(f"   训练集大小: {self.X_train.shape}")
        print(f"   测试集大小: {self.X_test.shape}")
        print(f"   数据范围: [{self.scaled_data.min():.4f}, {self.scaled_data.max():.4f}]")

        return self.X_train, self.y_train, self.X_test, self.y_test


# 保持原有的神经网络模型类不变
class SimpleRNN(nn.Module):
    """简单RNN模型"""

    def __init__(self, input_size=1, hidden_size=50, num_layers=2, output_size=1, dropout=0.2):
        super(SimpleRNN, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.rnn = nn.RNN(input_size, hidden_size, num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.rnn(x, h0)
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        return out


class LSTMModel(nn.Module):
    """LSTM模型"""

    def __init__(self, input_size=1, hidden_size=50, num_layers=2, output_size=1, dropout=0.2):
        super(LSTMModel, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        out, _ = self.lstm(x, (h0, c0))
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        return out


class ModelTrainer:
    """模型训练类"""

    def __init__(self, model, device='cpu'):
        self.model = model.to(device)
        self.device = device
        self.train_losses = []
        self.val_losses = []

    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32, learning_rate=0.001):
        """训练模型"""

        X_train_tensor = torch.FloatTensor(X_train).unsqueeze(-1).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val).unsqueeze(-1).to(self.device)
        y_val_tensor = torch.FloatTensor(y_val).to(self.device)

        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)

        print("\n=== 开始训练 ===")
        best_val_loss = float('inf')
        patience_counter = 0
        early_stopping_patience = 20

        for epoch in range(epochs):
            self.model.train()
            epoch_train_loss = 0

            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs.squeeze(), batch_y)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                optimizer.step()
                epoch_train_loss += loss.item()

            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_val_tensor)
                val_loss = criterion(val_outputs.squeeze(), y_val_tensor)

            avg_train_loss = epoch_train_loss / len(train_loader)
            self.train_losses.append(avg_train_loss)
            self.val_losses.append(val_loss.item())

            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1

            if patience_counter >= early_stopping_patience:
                print(f"早停机制触发，在epoch {epoch + 1}停止训练")
                self.model.load_state_dict(self.best_model_state)
                break

            if (epoch + 1) % 20 == 0:
                print(
                    f'Epoch [{epoch + 1}/{epochs}], Train Loss: {avg_train_loss:.6f}, Val Loss: {val_loss.item():.6f}')

        print("✅ 训练完成!")
        self.plot_training_curves()

    def plot_training_curves(self):
        """绘制训练曲线"""
        plt.figure(figsize=(10, 5))
        plt.plot(self.train_losses, label='训练损失')
        plt.plot(self.val_losses, label='验证损失')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('训练过程中的损失变化')
        plt.legend()
        plt.grid(True)
        plt.show()

    def predict(self, X_test):
        """预测"""
        self.model.eval()
        with torch.no_grad():
            X_test_tensor = torch.FloatTensor(X_test).unsqueeze(-1).to(self.device)
            predictions = self.model(X_test_tensor)
            return predictions.cpu().numpy()


class ModelEvaluator:
    """模型评估类"""

    def __init__(self, scaler):
        self.scaler = scaler

    def evaluate(self, y_true, y_pred, tolerance_percent=8):
        """评估模型性能"""

        y_true_orig = self.scaler.inverse_transform(y_true.reshape(-1, 1)).flatten()
        y_pred_orig = self.scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()

        percentage_errors = np.abs((y_true_orig - y_pred_orig) / y_true_orig) * 100
        accuracy = np.mean(percentage_errors <= tolerance_percent) * 100

        mse = mean_squared_error(y_true_orig, y_pred_orig)
        mae = mean_absolute_error(y_true_orig, y_pred_orig)
        rmse = np.sqrt(mse)

        # 计算R²
        ss_res = np.sum((y_true_orig - y_pred_orig) ** 2)
        ss_tot = np.sum((y_true_orig - np.mean(y_true_orig)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

        results = {
            'accuracy': accuracy,
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'mean_error_percent': np.mean(percentage_errors),
            'y_true': y_true_orig,
            'y_pred': y_pred_orig,
            'percentage_errors': percentage_errors
        }

        return results

    def plot_results(self, results, model_name):
        """绘制结果图表"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        axes[0, 0].plot(results['y_true'], label='真实值', alpha=0.7)
        axes[0, 0].plot(results['y_pred'], label='预测值', alpha=0.7)
        axes[0, 0].set_title(f'{model_name} - 预测 vs 真实值')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        axes[0, 1].scatter(results['y_true'], results['y_pred'], alpha=0.5)
        axes[0, 1].plot([results['y_true'].min(), results['y_true'].max()],
                        [results['y_true'].min(), results['y_true'].max()], 'r--', lw=2)
        axes[0, 1].set_xlabel('真实值')
        axes[0, 1].set_ylabel('预测值')
        axes[0, 1].set_title('预测值 vs 真实值散点图')
        axes[0, 1].grid(True)

        axes[1, 0].hist(results['percentage_errors'], bins=30, alpha=0.7, edgecolor='black')
        axes[1, 0].axvline(x=8, color='r', linestyle='--', label='8%误差线')
        axes[1, 0].set_xlabel('误差百分比 (%)')
        axes[1, 0].set_ylabel('频次')
        axes[1, 0].set_title('误差分布')
        axes[1, 0].legend()
        axes[1, 0].grid(True)

        axes[1, 1].plot(results['percentage_errors'])
        axes[1, 1].axhline(y=8, color='r', linestyle='--', label='8%误差线')
        axes[1, 1].set_xlabel('时间步')
        axes[1, 1].set_ylabel('误差百分比 (%)')
        axes[1, 1].set_title('误差随时间变化')
        axes[1, 1].legend()
        axes[1, 1].grid(True)

        plt.tight_layout()
        plt.show()

        print(f"\n=== {model_name} 模型评估结果 ===")
        print(f"准确率 (误差≤8%): {results['accuracy']:.2f}%")
        print(f"平均误差百分比: {results['mean_error_percent']:.2f}%")
        print(f"RMSE: {results['rmse']:.4f}")
        print(f"MAE: {results['mae']:.4f}")
        print(f"R²: {results['r2']:.4f}")
        print(f"最大误差百分比: {np.max(results['percentage_errors']):.2f}%")
        print(f"最小误差百分比: {np.min(results['percentage_errors']):.2f}%")


def save_models_for_api(lstm_model, scaler, processor, lstm_results):
    """保存模型供API使用 - 新增功能"""

    print("\n" + "=" * 60)
    print("💾 保存API兼容的模型文件")
    print("=" * 60)

    # 创建models目录
    os.makedirs('models', exist_ok=True)

    try:
        # 1. 保存完整LSTM模型（包含结构和权重）
        model_path = 'models/lstm_model.pth'
        torch.save(lstm_model, model_path)
        print(f"✅ LSTM模型已保存到: {model_path}")

        # 2. 保存数据缩放器
        scaler_path = 'models/scaler.pkl'
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        print(f"✅ 数据缩放器已保存到: {scaler_path}")

        # 3. 保存模型元数据
        metadata = {
            'model_type': 'LSTM',
            'stock_symbol': processor.symbol,
            'sequence_length': 60,
            'input_size': 1,
            'hidden_size': lstm_model.hidden_size,
            'num_layers': lstm_model.num_layers,
            'model_metrics': {
                'mae': float(lstm_results['mae']),
                'rmse': float(lstm_results['rmse']),
                'r2': float(lstm_results['r2']),
                'accuracy': float(lstm_results['accuracy']),
                'mean_error_percent': float(lstm_results['mean_error_percent'])
            },
            'data_info': {
                'total_records': len(processor.data),
                'date_range': {
                    'start': processor.data.index[0].strftime('%Y-%m-%d'),
                    'end': processor.data.index[-1].strftime('%Y-%m-%d')
                },
                'price_range': {
                    'min': float(processor.data['Close'].min()),
                    'max': float(processor.data['Close'].max())
                }
            },
            'scaler_info': {
                'feature_range': scaler.feature_range,
                'data_min': float(scaler.data_min_[0]),
                'data_max': float(scaler.data_max_[0]),
                'scale': float(scaler.scale_[0])
            },
            'created_at': datetime.now().isoformat()
        }

        metadata_path = 'models/model_metadata.json'
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        print(f"✅ 模型元数据已保存到: {metadata_path}")

        # 4. 测试保存的模型是否能正常加载
        print(f"\n🧪 测试模型加载和预测功能...")

        # 测试加载模型
        loaded_model = torch.load(model_path, map_location='cpu', weights_only=False)
        loaded_model.eval()

        # 测试加载缩放器
        with open(scaler_path, 'rb') as f:
            loaded_scaler = pickle.load(f)

        # 创建测试数据（使用真实的最后60个价格点）
        test_prices = processor.data['Close'].iloc[-60:].values
        scaled_test = loaded_scaler.transform(test_prices.reshape(-1, 1))

        # 测试预测
        test_input = torch.FloatTensor(scaled_test.reshape(1, 60, 1))
        with torch.no_grad():
            test_prediction = loaded_model(test_input)

        # 反归一化
        predicted_price = loaded_scaler.inverse_transform(test_prediction.numpy())[0][0]
        current_price = test_prices[-1]

        print(f"   ✅ 模型加载测试成功!")
        print(f"   📊 测试预测结果:")
        print(f"      当前价格: ${current_price:.2f}")
        print(f"      预测价格: ${predicted_price:.2f}")
        print(f"      预测变化: {((predicted_price - current_price) / current_price) * 100:+.2f}%")

        # 5. 创建API使用说明
        api_usage_guide = f"""
# API模型使用说明

## 模型信息
- 股票代码: {processor.symbol}
- 模型类型: LSTM
- 序列长度: 60天
- 训练数据: {len(processor.data)}条记录 ({processor.data.index[0].strftime('%Y-%m-%d')} 到 {processor.data.index[-1].strftime('%Y-%m-%d')})

## 模型性能
- 准确率 (误差≤8%): {lstm_results['accuracy']:.2f}%
- MAE: {lstm_results['mae']:.4f}
- RMSE: {lstm_results['rmse']:.4f}
- R²: {lstm_results['r2']:.4f}

## 使用方法
1. 启动API服务器: python app.py
2. 测试API功能: python test_api.py
3. API将自动加载这些模型文件进行预测

## 文件说明
- lstm_model.pth: 完整的LSTM模型
- scaler.pkl: 数据标准化器
- model_metadata.json: 模型元数据信息
"""

        with open('models/README.md', 'w', encoding='utf-8') as f:
            f.write(api_usage_guide)
        print(f"✅ API使用说明已保存到: models/README.md")

        print(f"\n🎉 所有API兼容文件保存成功!")
        return True

    except Exception as e:
        print(f"❌ 保存API模型文件时出错: {e}")
        return False


def test_api_compatibility():
    """测试API兼容性"""

    print(f"\n🔧 测试API兼容性...")

    try:
        # 检查必要文件是否存在
        required_files = [
            'models/lstm_model.pth',
            'models/scaler.pkl',
            'models/model_metadata.json'
        ]

        missing_files = []
        for file_path in required_files:
            if not os.path.exists(file_path):
                missing_files.append(file_path)

        if missing_files:
            print(f"❌ 缺少必要文件: {missing_files}")
            return False

        # 模拟API加载过程
        print("   测试模型加载...")
        lstm_model = torch.load('models/lstm_model.pth', map_location='cpu', weights_only=False)
        lstm_model.eval()

        print("   测试缩放器加载...")
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)

        print("   测试元数据加载...")
        with open('models/model_metadata.json', 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        print("   测试预测功能...")
        # 创建模拟的60天股价数据
        test_data = np.random.uniform(150, 200, 60)
        scaled_data = scaler.transform(test_data.reshape(-1, 1))
        input_tensor = torch.FloatTensor(scaled_data.reshape(1, 60, 1))

        with torch.no_grad():
            prediction = lstm_model(input_tensor)

        predicted_price = scaler.inverse_transform(prediction.numpy())[0][0]

        print(f"   ✅ API兼容性测试通过!")
        print(f"   📊 测试结果: 预测价格 ${predicted_price:.2f}")

        return True

    except Exception as e:
        print(f"   ❌ API兼容性测试失败: {e}")
        return False


def main():
    """主函数"""
    print("🚀 === 基于多智能体的填值预测实验 ===\n")

    # 1. 数据获取和预处理
    print("📊 1. 数据获取和预处理...")
    processor = AlternativeStockDataProcessor(symbol='AAPL', period='2y')

    # 可选：如果你有Alpha Vantage API密钥，可以传入
    # alpha_vantage_key = "YOUR_API_KEY_HERE"  # 替换为你的API密钥
    alpha_vantage_key = None

    if not processor.fetch_data(alpha_vantage_key=alpha_vantage_key):
        print("❌ 数据获取失败，程序终止")
        return None

    # 数据预处理
    X_train, y_train, X_test, y_test = processor.preprocess_data(sequence_length=60)

    # 分割验证集和测试集
    split_idx = len(X_test) // 2
    X_val, y_val = X_test[:split_idx], y_test[:split_idx]
    X_test, y_test = X_test[split_idx:], y_test[split_idx:]

    print(f"\n📈 最终数据集大小:")
    print(f"   训练集: {X_train.shape}")
    print(f"   验证集: {X_val.shape}")
    print(f"   测试集: {X_test.shape}")

    # 检查GPU可用性
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️ 使用设备: {device}")

    # 2. RNN模型训练
    print("\n🧠 2. RNN模型训练...")
    rnn_model = SimpleRNN(input_size=1, hidden_size=128, num_layers=3, dropout=0.1)
    rnn_trainer = ModelTrainer(rnn_model, device)
    rnn_trainer.train(X_train, y_train, X_val, y_val, epochs=150, batch_size=32, learning_rate=0.0005)

    # 3. LSTM模型训练
    print("\n🧠 3. LSTM模型训练...")
    lstm_model = LSTMModel(input_size=1, hidden_size=128, num_layers=3, dropout=0.1)
    lstm_trainer = ModelTrainer(lstm_model, device)
    lstm_trainer.train(X_train, y_train, X_val, y_val, epochs=150, batch_size=32, learning_rate=0.0005)

    # 4. 模型预测和评估
    print("\n📊 4. 模型评估...")
    evaluator = ModelEvaluator(processor.scaler)

    # RNN预测和评估
    rnn_predictions = rnn_trainer.predict(X_test)
    rnn_results = evaluator.evaluate(y_test, rnn_predictions.flatten())
    evaluator.plot_results(rnn_results, "RNN")

    # LSTM预测和评估
    lstm_predictions = lstm_trainer.predict(X_test)
    lstm_results = evaluator.evaluate(y_test, lstm_predictions.flatten())
    evaluator.plot_results(lstm_results, "LSTM")

    # 5. 结果比较
    print("\n" + "=" * 60)
    print("🏆 5. 最终结果比较:")
    print("=" * 60)
    print(f"RNN 模型准确率:  {rnn_results['accuracy']:.2f}%")
    print(f"LSTM 模型准确率: {lstm_results['accuracy']:.2f}%")
    print("-" * 60)

    # 检查是否达到95%准确率目标
    target_accuracy = 95.0

    if rnn_results['accuracy'] >= target_accuracy:
        print(f"✅ RNN模型达到{target_accuracy}%以上准确率要求")
    else:
        print(f"❌ RNN模型未达到{target_accuracy}%准确率要求 (差距: {target_accuracy - rnn_results['accuracy']:.2f}%)")

    if lstm_results['accuracy'] >= target_accuracy:
        print(f"✅ LSTM模型达到{target_accuracy}%以上准确率要求")
    else:
        print(f"❌ LSTM模型未达到{target_accuracy}%准确率要求 (差距: {target_accuracy - lstm_results['accuracy']:.2f}%)")

    # 保存原有的模型文件
    torch.save(rnn_model.state_dict(), 'rnn_model.pth')
    torch.save(lstm_model.state_dict(), 'lstm_model.pth')
    print(f"\n💾 模型已保存为 rnn_model.pth 和 lstm_model.pth")

    # 保存scaler用于后续预测
    import joblib
    joblib.dump(processor.scaler, 'scaler.pkl')
    print("📊 数据缩放器已保存为 scaler.pkl")

    # === 新增：保存API兼容的模型文件 ===
    api_save_success = save_models_for_api(
        lstm_model=lstm_trainer.model,  # 使用训练好的模型
        scaler=processor.scaler,  # 使用数据处理器的scaler
        processor=processor,  # 传入处理器
        lstm_results=lstm_results  # 传入LSTM结果
    )

    if api_save_success:
        # 测试API兼容性
        api_test_success = test_api_compatibility()

        if api_test_success:
            print(f"\n🎉 API模型文件保存和测试成功!")
            print(f"📋 接下来可以执行:")
            print(f"   1. python app.py        # 启动API服务器")
            print(f"   2. python test_api.py   # 测试API功能")
            print(f"   3. API将使用你们训练的真实LSTM模型进行预测!")
        else:
            print(f"\n⚠️ API兼容性测试失败，请检查模型文件")
    else:
        print(f"\n❌ API模型文件保存失败")

    # 生成实验报告摘要
    print("\n" + "=" * 60)
    print("📋 实验报告摘要:")
    print("=" * 60)
    print(f"实验名称: 基于多智能体的填值预测")
    print(f"使用框架: PyTorch")
    print(f"数据来源: {processor.symbol} 股票数据 ({len(processor.data)} 条记录)")
    print(
        f"数据时间: {processor.data.index[0].strftime('%Y-%m-%d')} 到 {processor.data.index[-1].strftime('%Y-%m-%d')}")
    print(f"序列长度: 60天")
    print(f"准确率定义: 误差在8%以内的预测比例")
    print(f"最终结果: RNN={rnn_results['accuracy']:.2f}%, LSTM={lstm_results['accuracy']:.2f}%")
    print(f"最佳模型: {'LSTM' if lstm_results['accuracy'] > rnn_results['accuracy'] else 'RNN'}")
    print(f"API集成: {'成功' if api_save_success else '失败'}")

    return {
        'RNN': rnn_results,
        'LSTM': lstm_results,
        'processor': processor
    }


# 运行实验
if __name__ == "__main__":
    results = main()