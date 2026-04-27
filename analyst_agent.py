import os
from dotenv import load_dotenv

# 从项目根目录的 .env 文件中安全读取敏感配置
load_dotenv()

# 如果国内用户请求大模型API遇到网络超时，可以取消下方注释开启代理
# PROXY_PORT = "你的代理端口" 
# os.environ['http_proxy'] = f'http://127.0.0.1:{PROXY_PORT}'
# os.environ['https_proxy'] = f'http://127.0.0.1:{PROXY_PORT}'

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

# ==========================================
# 1. 打造给 AI 用的工具箱
# ==========================================
# ⚠️ 注意：函数下方的三重引号注释 (docstring) 极其重要！
# 大模型就是靠阅读这段注释，来决定要不要用这个工具，以及怎么传参数的。
@tool
def calculate_ts_percentage(pts: int, fga: int, fta: int) -> float:
    """
    计算篮球球员的单场真实命中率 (True Shooting Percentage, TS%).
    参数:
        pts (int): 总得分 (Points)
        fga (int): 投篮出手数 (Field Goal Attempts)
        fta (int): 罚球出手数 (Free Throw Attempts)
    返回:
        float: 真实命中率的百分比值
    """
    if fga == 0 and fta == 0:
        return 0.0
    
    # TS% 核心计算公式
    ts = pts / (2 * (fga + 0.44 * fta))
    return round(ts * 100, 2)

tools = [calculate_ts_percentage]

# ==========================================
# 2. 唤醒大模型大脑
# ==========================================
API_KEY = os.environ.get("ZHIPU_API_KEY")
if not API_KEY:
    raise ValueError("系统找不到 API Key！请检查根目录的 .env 文件是否配置了 ZHIPU_API_KEY。")

BASE_URL = "https://open.bigmodel.cn/api/paas/v4"

llm = ChatOpenAI(
    api_key=API_KEY, 
    base_url=BASE_URL, 
    model="glm-4-flash", 
    temperature=0.1 # 分析数据的任务，温度调低，让回答更严谨
)

# ==========================================
# 3. 组装数据分析师 Agent (智能体)
# ==========================================
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一位顶级的 NBA 数据分析师。你有计算高阶数据的专属工具。请利用工具计算出精确结果后，给出专业的篮球评价。"),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"), 
])

agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# ==========================================
# 4. 测试运行
# ==========================================
if __name__ == "__main__":
    print("\n📊 首席数据分析师已就位！\n")
    
    # 让我们拿科比经典的 81 分之夜来考考它
    question = "昨晚科比狂砍81分，全场投篮46次，罚球20次。请帮我算算他这场比赛的真实命中率是多少？这种效率在NBA历史上算什么水平？"
    print(f"总经理提问：{question}\n")
    
    # 启动 Agent！
    result = agent_executor.invoke({"input": question})
    
    print("\n==================================")
    print("最终分析报告：\n")
    print(result['output'])