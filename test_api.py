"""
DeepSeek API 连接测试脚本
用于验证DeepSeek API配置是否正确
"""

import os
import sys
import requests
import json
from datetime import datetime

# 尝试加载.env文件
try:
    from dotenv import load_dotenv

    load_dotenv()
    print("✅ 已加载.env文件")
except ImportError:
    print("⚠️ 未安装python-dotenv，将使用系统环境变量")


def test_deepseek_connection():
    """测试DeepSeek API连接"""

    print("=" * 60)
    print("🔍 DeepSeek API 连接测试")
    print("=" * 60)

    # 获取API配置
    api_key = os.environ.get('DEEPSEEK_API_KEY')
    model = os.environ.get('DEEPSEEK_MODEL', 'deepseek-chat')
    base_url = os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com/v1')

    # 检查API密钥
    if not api_key or api_key == 'your-deepseek-api-key':
        print("❌ 错误: 未设置有效的DEEPSEEK_API_KEY")
        print("请设置环境变量或在.env文件中配置")
        return False

    print(f"📝 配置信息:")
    print(f"   API密钥: {api_key[:10]}...{api_key[-4:]}")
    print(f"   模型: {model}")
    print(f"   API地址: {base_url}")
    print("-" * 60)

    # 准备测试请求
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # 简单的测试消息
    test_payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "你是一个友好的助手。请用简短的一句话回答。"
            },
            {
                "role": "user",
                "content": "请说'DeepSeek API连接成功！'"
            }
        ],
        "max_tokens": 50,
        "temperature": 0.7
    }

    try:
        print("🚀 发送测试请求...")

        response = requests.post(
            f"{base_url}/chat/completions",
            headers=headers,
            json=test_payload,
            timeout=30
        )

        print(f"📡 响应状态码: {response.status_code}")

        if response.status_code == 200:
            data = response.json()

            # 提取回复内容
            if "choices" in data and len(data["choices"]) > 0:
                reply = data["choices"][0]["message"]["content"]
                tokens_used = data.get("usage", {}).get("total_tokens", 0)

                print("✅ API连接成功！")
                print(f"🤖 DeepSeek回复: {reply}")
                print(f"📊 Token使用: {tokens_used}")

                return True
            else:
                print("⚠️ API返回格式异常")
                print(f"响应内容: {json.dumps(data, indent=2, ensure_ascii=False)}")
                return False

        elif response.status_code == 401:
            print("❌ API密钥无效或未授权")
            print("请检查你的DEEPSEEK_API_KEY是否正确")
            return False

        elif response.status_code == 429:
            print("⚠️ API调用频率限制")
            print("请稍后再试或检查账户配额")
            return False

        else:
            print(f"❌ API调用失败")
            print(f"错误信息: {response.text}")
            return False

    except requests.exceptions.Timeout:
        print("❌ 请求超时")
        print("请检查网络连接或稍后再试")
        return False

    except requests.exceptions.ConnectionError:
        print("❌ 连接失败")
        print("请检查网络连接和API地址")
        return False

    except Exception as e:
        print(f"❌ 发生错误: {e}")
        return False


def test_stock_analysis():
    """测试股票分析功能"""

    print("\n" + "=" * 60)
    print("📈 测试股票分析功能")
    print("=" * 60)

    try:
        from llm_analyzer import LLMAnalyzer, PredictionData, MarketContext

        # 创建分析器
        analyzer = LLMAnalyzer()

        if not analyzer.api_enabled:
            print("⚠️ API未启用，将使用模拟分析")
        else:
            print("✅ LLM分析器已初始化")

        # 创建测试数据
        test_data = PredictionData(
            stock_symbol="测试股票",
            current_price=100.0,
            predicted_prices=[102.0, 103.5, 101.8, 104.2, 105.0],
            prediction_dates=["2024-08-12", "2024-08-13", "2024-08-14", "2024-08-15", "2024-08-16"],
            confidence_score=0.75,
            model_metrics={"mae": 2.5, "rmse": 3.2, "r2": 0.82},
            trend_direction="上涨"
        )

        market_context = MarketContext(
            market_index=4500.0,
            sector_performance="行业表现良好"
        )

        print("📊 生成分析报告...")
        result = analyzer.generate_analysis(test_data, market_context)

        if result["success"]:
            print("✅ 分析生成成功！")
            print(f"📝 使用模型: {result['model_used']}")
            print(f"⏱️ 生成时间: {result['generated_at']}")
            print(f"📊 Token使用: {result['tokens_used']}")

            if result.get('note'):
                print(f"📌 备注: {result['note']}")

            print("\n📄 分析内容预览:")
            print("-" * 60)
            preview = result['analysis_text']
            print(preview + "..." if len(result['analysis_text']) > 300 else preview)

            return True
        else:
            print("❌ 分析生成失败")
            return False

    except ImportError:
        print("❌ 无法导入llm_analyzer模块")
        print("请确保llm_analyzer.py文件存在")
        return False
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        return False


def main():
    """主测试函数"""

    print("🚀 开始DeepSeek API测试")
    print(f"⏰ 测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 测试API连接
    connection_ok = test_deepseek_connection()

    # 测试股票分析
    if connection_ok:
        analysis_ok = test_stock_analysis()
    else:
        print("\n⚠️ 跳过股票分析测试（API连接失败）")
        analysis_ok = False

    # 总结
    print("\n" + "=" * 60)
    print("📊 测试总结")
    print("=" * 60)

    if connection_ok and analysis_ok:
        print("🎉 所有测试通过！")
        print("✅ DeepSeek API配置正确")
        print("✅ 可以开始使用股票分析功能")
    elif connection_ok:
        print("⚠️ 部分测试通过")
        print("✅ API连接正常")
        print("❌ 股票分析功能可能存在问题")
    else:
        print("❌ 测试失败")
        print("请检查以下内容：")
        print("1. DEEPSEEK_API_KEY是否正确设置")
        print("2. 网络连接是否正常")
        print("3. DeepSeek账户是否有足够的额度")

    print("\n💡 提示：")
    print("- 如需帮助，请查看 DeepSeek_Setup_Guide.md")
    print("- 官方文档：https://platform.deepseek.com/docs")


if __name__ == "__main__":
    main()