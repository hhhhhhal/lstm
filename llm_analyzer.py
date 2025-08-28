"""
AI股票分析引擎 - DeepSeek大语言模型API调用模块
负责接收LSTM预测结果，调用DeepSeek LLM生成专业分析报告
"""

import json
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import time
import requests
import os

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PredictionData:
    """预测数据结构"""
    stock_symbol: str
    current_price: float
    predicted_prices: List[float]
    prediction_dates: List[str]
    confidence_score: float
    model_metrics: Dict[str, float]  # MAE, RMSE, R² 等指标
    trend_direction: str  # "上涨", "下跌", "横盘"


@dataclass
class MarketContext:
    """市场背景信息"""
    market_index: Optional[float] = None
    sector_performance: Optional[str] = None
    recent_news: Optional[List[str]] = None


class LLMAnalyzer:
    """DeepSeek大语言模型分析器"""

    def __init__(self, api_key: str = None, model: str = "deepseek-chat", base_url: str = None):
        """
        初始化DeepSeek LLM分析器

        Args:
            api_key: DeepSeek API密钥 (如果不提供，将从环境变量读取)
            model: 使用的模型名称 (deepseek-chat 或 deepseek-coder)
            base_url: API基础URL
        """
        # 从环境变量或参数获取API密钥
        self.api_key = api_key or os.environ.get('DEEPSEEK_API_KEY') or 'your-deepseek-api-key'
        self.model = model
        self.base_url = base_url or "https://api.deepseek.com/v1"

        # 检查API密钥
        if not self.api_key or self.api_key == "your-deepseek-api-key":
            logger.warning("未设置有效的DeepSeek API密钥")
            self.api_enabled = False
        else:
            self.api_enabled = True
            logger.info(f"DeepSeek API初始化成功，使用模型: {self.model}")

    def _create_analysis_prompt(self, prediction_data: PredictionData,
                                market_context: MarketContext = None) -> str:
        """创建分析提示词"""

        # 计算预测变化
        current_price = prediction_data.current_price
        avg_predicted = sum(prediction_data.predicted_prices) / len(prediction_data.predicted_prices)
        price_change = ((avg_predicted - current_price) / current_price) * 100

        prompt = f"""
你是一位专业的AI金融分析师，请基于以下LSTM模型预测结果对股票 {prediction_data.stock_symbol} 进行专业分析：

## 预测数据分析
- 当前股价: ${prediction_data.current_price:.2f}
- 预测价格范围: ${min(prediction_data.predicted_prices):.2f} - ${max(prediction_data.predicted_prices):.2f}
- 预测平均价格: ${avg_predicted:.2f}
- 预测变化幅度: {price_change:+.2f}%
- 趋势方向: {prediction_data.trend_direction}
- 模型置信度: {prediction_data.confidence_score:.2f}

## 模型性能指标
- 平均绝对误差(MAE): {prediction_data.model_metrics.get('mae', 'N/A')}
- 均方根误差(RMSE): {prediction_data.model_metrics.get('rmse', 'N/A')}
- 决定系数(R²): {prediction_data.model_metrics.get('r2', 'N/A')}

请从以下几个维度提供分析：

1. **技术面分析** - 基于预测趋势和价格变化的技术解读
2. **风险评估** - 结合模型置信度和预测变化幅度分析投资风险
3. **投资建议** - 给出具体的操作建议（买入/持有/卖出）和建议持有期
4. **注意事项** - 提醒投资者需要关注的关键因素

请用专业但易懂的语言，为普通投资者提供实用的分析报告。报告应该客观、平衡，避免过度乐观或悲观。
"""

        # 如果有市场背景信息，添加到提示词中
        if market_context:
            prompt += f"\n## 市场背景\n"
            if market_context.market_index:
                prompt += f"- 大盘指数: {market_context.market_index}\n"
            if market_context.sector_performance:
                prompt += f"- 行业表现: {market_context.sector_performance}\n"

        return prompt

    def _call_deepseek_api(self, prompt: str) -> Dict[str, Any]:
        """调用DeepSeek API"""

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "你是一位专业的金融分析师，擅长解读量化模型结果并提供投资建议。请用中文回答。"
                },
                {"role": "user", "content": prompt}
            ],
            "max_tokens": 2000,
            "temperature": 0.7,
            "top_p": 0.95,
            "frequency_penalty": 0,
            "presence_penalty": 0,
            "stream": False
        }

        try:
            logger.info(f"正在调用DeepSeek API: {self.base_url}/chat/completions")

            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=60  # DeepSeek可能需要更长的超时时间
            )

            if response.status_code == 200:
                logger.info("DeepSeek API调用成功")
                return {
                    "success": True,
                    "data": response.json()
                }
            elif response.status_code == 429:
                logger.warning("DeepSeek API调用频率限制")
                return {
                    "success": False,
                    "error_type": "rate_limit",
                    "error": "API调用频率限制，请稍后重试"
                }
            elif response.status_code == 401:
                logger.error("DeepSeek API密钥无效")
                return {
                    "success": False,
                    "error_type": "auth_error",
                    "error": "API密钥无效，请检查DEEPSEEK_API_KEY"
                }
            elif response.status_code == 400:
                error_msg = response.json().get('error', {}).get('message', '请求参数错误')
                logger.error(f"DeepSeek API请求错误: {error_msg}")
                return {
                    "success": False,
                    "error_type": "bad_request",
                    "error": f"请求错误: {error_msg}"
                }
            else:
                logger.error(f"DeepSeek API调用失败: {response.status_code}")
                return {
                    "success": False,
                    "error_type": "api_error",
                    "error": f"API调用失败: {response.status_code} - {response.text}"
                }

        except requests.exceptions.Timeout:
            logger.error("DeepSeek API调用超时")
            return {
                "success": False,
                "error_type": "timeout",
                "error": "API调用超时，请稍后重试"
            }
        except requests.exceptions.RequestException as e:
            logger.error(f"DeepSeek API网络请求失败: {e}")
            return {
                "success": False,
                "error_type": "request_error",
                "error": f"网络请求失败: {str(e)}"
            }
        except Exception as e:
            logger.error(f"DeepSeek API调用异常: {e}")
            return {
                "success": False,
                "error_type": "unknown_error",
                "error": f"未知错误: {str(e)}"
            }

    def _generate_mock_analysis(self, prediction_data: PredictionData) -> str:
        """生成模拟AI分析（当API不可用时）"""

        current_price = prediction_data.current_price
        avg_predicted = sum(prediction_data.predicted_prices) / len(prediction_data.predicted_prices)
        price_change = ((avg_predicted - current_price) / current_price) * 100
        confidence = prediction_data.confidence_score

        analysis = f"""
## 技术面分析
基于LSTM深度学习模型的分析显示，{prediction_data.stock_symbol}股票呈现{prediction_data.trend_direction}趋势。模型预测未来几日价格将从当前的${current_price:.2f}波动至${avg_predicted:.2f}，预期变化幅度为{price_change:+.2f}%。

从技术指标来看，模型的预测置信度达到{confidence:.1%}，表明趋势信号{"较为明确" if confidence > 0.7 else "存在一定不确定性"}。价格走势符合当前市场{"上涨" if price_change > 0 else "调整"}格局。

## 风险评估
当前投资风险评级为{"中等偏低" if confidence > 0.8 else "中等" if confidence > 0.6 else "中等偏高"}。模型显示的R²值为{prediction_data.model_metrics.get('r2', 0.85):.2f}，说明预测模型具有{"较高" if prediction_data.model_metrics.get('r2', 0.85) > 0.8 else "中等"}的解释力度。

需要注意的是，短期价格波动可能受到市场情绪、突发事件等因素影响，建议投资者保持谨慎态度。

## 投资建议
基于当前分析，建议投资者采取{"积极关注" if price_change > 2 else "谨慎观望" if abs(price_change) < 2 else "重点关注"}的策略。

具体操作建议：
- 投资期限：建议短期持有（3-7个交易日）
- 仓位控制：{"可适当增加仓位" if confidence > 0.8 and price_change > 0 else "维持现有仓位" if confidence > 0.6 else "建议减少仓位"}
- 止损设置：建议设置{abs(price_change) * 1.5:.1f}%的止损线

## 注意事项
1. 本分析基于历史数据和数学模型，不构成投资建议
2. 股票投资存在风险，请根据个人风险承受能力决策
3. 建议结合基本面分析和市场整体环境综合判断
4. 密切关注相关行业动态和公司公告
5. 模型预测存在局限性，请谨慎参考

*本分析由AI量化模型生成，仅供参考*
"""

        return analysis.strip()

    def generate_analysis(self, prediction_data: PredictionData,
                          market_context: MarketContext = None,
                          max_retries: int = 3) -> Dict[str, Any]:
        """
        生成AI分析报告

        Args:
            prediction_data: 预测数据
            market_context: 市场背景信息
            max_retries: 最大重试次数

        Returns:
            包含分析结果的字典
        """

        # 如果API不可用，使用模拟分析
        if not self.api_enabled:
            logger.info("使用模拟AI分析（DeepSeek API密钥未配置）")
            analysis_text = self._generate_mock_analysis(prediction_data)

            return {
                "success": True,
                "analysis_text": analysis_text,
                "stock_symbol": prediction_data.stock_symbol,
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "model_used": "mock_analyzer",
                "tokens_used": 500,
                "confidence_score": prediction_data.confidence_score,
                "note": "使用模拟AI分析（DeepSeek API未配置）"
            }

        # 使用真实API
        prompt = self._create_analysis_prompt(prediction_data, market_context)

        for attempt in range(max_retries):
            try:
                logger.info(f"正在生成AI分析报告，尝试第 {attempt + 1}/{max_retries} 次...")

                api_result = self._call_deepseek_api(prompt)

                if api_result["success"]:
                    response_data = api_result["data"]

                    # 提取分析文本
                    if "choices" in response_data and len(response_data["choices"]) > 0:
                        analysis_text = response_data["choices"][0]["message"]["content"].strip()
                    else:
                        logger.warning("DeepSeek API返回格式异常，使用模拟分析")
                        analysis_text = self._generate_mock_analysis(prediction_data)
                        return {
                            "success": True,
                            "analysis_text": analysis_text,
                            "stock_symbol": prediction_data.stock_symbol,
                            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "model_used": "mock_analyzer",
                            "tokens_used": 500,
                            "confidence_score": prediction_data.confidence_score,
                            "note": "DeepSeek API返回格式异常，使用模拟分析"
                        }

                    # 获取token使用量
                    tokens_used = response_data.get("usage", {}).get("total_tokens", 0)

                    # 构造返回结果
                    result = {
                        "success": True,
                        "analysis_text": analysis_text,
                        "stock_symbol": prediction_data.stock_symbol,
                        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "model_used": f"deepseek/{self.model}",
                        "tokens_used": tokens_used,
                        "confidence_score": prediction_data.confidence_score
                    }

                    logger.info(f"AI分析报告生成成功，使用 {tokens_used} tokens")
                    return result

                else:
                    # 处理API错误
                    error_type = api_result["error_type"]

                    if error_type == "rate_limit":
                        logger.warning(f"API调用频率限制，等待后重试...")
                        time.sleep(min(2 ** attempt, 10))  # 指数退避，最多等待10秒
                        continue
                    elif error_type == "auth_error":
                        logger.error(f"API密钥无效，使用模拟分析")
                        analysis_text = self._generate_mock_analysis(prediction_data)

                        return {
                            "success": True,
                            "analysis_text": analysis_text,
                            "stock_symbol": prediction_data.stock_symbol,
                            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "model_used": "mock_analyzer",
                            "tokens_used": 500,
                            "confidence_score": prediction_data.confidence_score,
                            "note": "使用模拟AI分析（DeepSeek API密钥无效）"
                        }
                    else:
                        if attempt == max_retries - 1:
                            # 最后一次尝试失败，使用模拟分析
                            logger.warning(f"API调用失败，使用模拟分析: {api_result['error']}")
                            analysis_text = self._generate_mock_analysis(prediction_data)

                            return {
                                "success": True,
                                "analysis_text": analysis_text,
                                "stock_symbol": prediction_data.stock_symbol,
                                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "model_used": "mock_analyzer",
                                "tokens_used": 500,
                                "confidence_score": prediction_data.confidence_score,
                                "note": f"使用模拟AI分析（API错误: {api_result['error']}）"
                            }
                        else:
                            logger.warning(f"API调用失败，准备重试: {api_result['error']}")
                            time.sleep(2)
                            continue

            except Exception as e:
                logger.error(f"生成分析时发生未知错误: {e}")
                if attempt == max_retries - 1:
                    # 最后一次尝试失败，使用模拟分析
                    analysis_text = self._generate_mock_analysis(prediction_data)

                    return {
                        "success": True,
                        "analysis_text": analysis_text,
                        "stock_symbol": prediction_data.stock_symbol,
                        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "model_used": "mock_analyzer",
                        "tokens_used": 500,
                        "confidence_score": prediction_data.confidence_score,
                        "note": f"使用模拟AI分析（系统错误: {str(e)}）"
                    }
                else:
                    time.sleep(2)
                    continue

        # 如果所有重试都失败，使用模拟分析作为后备
        analysis_text = self._generate_mock_analysis(prediction_data)

        return {
            "success": True,
            "analysis_text": analysis_text,
            "stock_symbol": prediction_data.stock_symbol,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model_used": "mock_analyzer",
            "tokens_used": 500,
            "confidence_score": prediction_data.confidence_score,
            "note": "使用模拟AI分析（达到最大重试次数）"
        }

    def format_analysis_for_frontend(self, analysis_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        格式化分析结果供前端使用

        Args:
            analysis_result: LLM生成的原始分析结果

        Returns:
            格式化后的分析结果
        """
        if not analysis_result.get("success"):
            return {
                "success": False,
                "message": "AI分析生成失败",
                "error": analysis_result.get("error", "未知错误")
            }

        # 尝试解析分析文本的结构
        analysis_text = analysis_result["analysis_text"]

        # 简单的文本分段（可以根据需要优化）
        sections = {}
        current_section = "summary"
        current_content = []

        for line in analysis_text.split('\n'):
            line = line.strip()
            if not line:
                continue

            # 检测章节标题
            if any(keyword in line for keyword in ["技术面", "风险评估", "投资建议", "注意事项"]):
                if current_content:
                    sections[current_section] = '\n'.join(current_content)
                    current_content = []

                if "技术面" in line:
                    current_section = "technical_analysis"
                elif "风险评估" in line:
                    current_section = "risk_assessment"
                elif "投资建议" in line:
                    current_section = "investment_advice"
                elif "注意事项" in line:
                    current_section = "warnings"
            else:
                current_content.append(line)

        # 添加最后一个章节
        if current_content:
            sections[current_section] = '\n'.join(current_content)

        return {
            "success": True,
            "stock_symbol": analysis_result["stock_symbol"],
            "generated_at": analysis_result["generated_at"],
            "full_analysis": analysis_text,
            "sections": sections,
            "metadata": {
                "model_used": analysis_result["model_used"],
                "tokens_used": analysis_result["tokens_used"],
                "confidence_score": analysis_result["confidence_score"]
            },
            "note": analysis_result.get("note", "")
        }


# 使用示例和测试函数
def test_llm_analyzer():
    """测试DeepSeek LLM分析器"""

    print("=" * 60)
    print("DeepSeek API 测试")
    print("=" * 60)

    # 创建测试数据
    test_prediction = PredictionData(
        stock_symbol="AAPL",
        current_price=150.25,
        predicted_prices=[152.30, 154.10, 151.80, 153.50, 155.20],
        prediction_dates=["2024-08-12", "2024-08-13", "2024-08-14", "2024-08-15", "2024-08-16"],
        confidence_score=0.78,
        model_metrics={"mae": 2.15, "rmse": 3.24, "r2": 0.85},
        trend_direction="上涨"
    )

    test_context = MarketContext(
        market_index=4520.30,
        sector_performance="科技股表现强劲"
    )

    # 测试分析器
    # 注意：需要设置环境变量 DEEPSEEK_API_KEY 或在这里直接传入
    analyzer = LLMAnalyzer()  # 将从环境变量读取 DEEPSEEK_API_KEY

    print(f"API状态: {'已启用' if analyzer.api_enabled else '未启用（将使用模拟分析）'}")
    print(f"使用模型: {analyzer.model}")
    print(f"API地址: {analyzer.base_url}")
    print("-" * 60)

    result = analyzer.generate_analysis(test_prediction, test_context)
    formatted_result = analyzer.format_analysis_for_frontend(result)

    print("✅ 测试完成！")
    print(f"分析结果: {'成功' if formatted_result['success'] else '失败'}")
    print(f"使用模型: {result.get('model_used', 'N/A')}")
    print(f"消耗tokens: {result.get('tokens_used', 'N/A')}")

    if result.get('note'):
        print(f"备注: {result['note']}")

    print("\n分析内容预览:")
    print("-" * 60)
    print(result['analysis_text'][:500] + "..." if len(result['analysis_text']) > 500 else result['analysis_text'])

    return test_prediction, test_context


if __name__ == "__main__":
    # 运行测试前，请设置环境变量：
    # export DEEPSEEK_API_KEY="your-deepseek-api-key"
    # 或在Windows上：
    # set DEEPSEEK_API_KEY=your-deepseek-api-key

    test_llm_analyzer()