import os
from dotenv import load_dotenv

# 自动加载项目根目录的 .env 文件
load_dotenv()

# 如果国内直连大模型 API 出现超时，请取消下方注释并修改为你的代理端口
# PROXY_PORT = "你的代理端口" 
# os.environ['http_proxy'] = f'http://127.0.0.1:{PROXY_PORT}'
# os.environ['https_proxy'] = f'http://127.0.0.1:{PROXY_PORT}'

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

# ==========================================
# 1. 模拟 MCP 核心机制：本地资源读取工具
# ==========================================
@tool
def read_local_tactics_board(file_name: str) -> str:
    """
    这是一个模拟 MCP (模型上下文协议) 的工具。
    用于安全地读取本地 local_context 文件夹下的绝密战术与薪资文件。
    参数:
        file_name (str): 要读取的文件名，例如 'lakers.md'
    返回:
        str: 文件的详细内容
    """
    base_dir = "./local_context"
    file_path = os.path.join(base_dir, file_name)
    
    if not os.path.exists(file_path):
        return f"错误：未找到文件 {file_name}。请确认文件名是否正确。"
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    return content

tools = [read_local_tactics_board]

# ==========================================
# 2. 唤醒大模型大脑 (安全加载配置)
# ==========================================
# 🚀 强制从环境变量读取 Key
API_KEY = os.environ.get("ZHIPU_API_KEY")
if not API_KEY:
    raise ValueError("系统找不到 API Key！请检查根目录的 .env 文件。")

BASE_URL = "https://open.bigmodel.cn/api/paas/v4"

llm = ChatOpenAI(
    api_key=API_KEY, 
    base_url=BASE_URL, 
    model="glm-4-flash", 
    temperature=0.2
)

# ==========================================
# 3. 组装总经理助理 Agent
# ==========================================
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是球队总经理的高级助理。你需要使用工具读取本地的内部文件，并基于文件内容为总经理提供交易和签约建议。"),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"), 
])

agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# ==========================================
# 4. 测试运行
# ==========================================
if __name__ == "__main__":
    print("\n📋 战术板系统已连接！\n")
    
    # 提出一个需要结合本地文件才能回答的复杂问题 (注意这里我改成了请求 lakers.md)
    question = "请查看本地的 lakers.md 文件，告诉我：以我们球队目前的薪资状况，能直接用空间签下李铁柱吗？如果不行，你有什么用现有特例签下他的建议？"
    print(f"总经理提问：{question}\n")
    
    result = agent_executor.invoke({"input": question})
    
    print("\n==================================")
    print("最终方案报告：\n")
    print(result['output'])