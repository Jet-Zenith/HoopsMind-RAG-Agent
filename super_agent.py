import os
from dotenv import load_dotenv
# 从根目录的 .env 文件加载环境变量，实现密钥隔离
load_dotenv()

# 如果国内直连大模型 API 出现网络超时，请取消下方注释并配置对应的代理端口
# PROXY_PORT = "你的代理端口" 
# os.environ['http_proxy'] = f'http://127.0.0.1:{PROXY_PORT}'
# os.environ['https_proxy'] = f'http://127.0.0.1:{PROXY_PORT}'


from langchain_openai import ChatOpenAI
from langchain_core.tools import tool, StructuredTool 
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ==========================================
# 1. 模块级静态工具 (不需要调用外部大变量的工具)
# ==========================================
@tool
def calculate_ts_percentage(pts: int, fga: int, fta: int) -> float:
    """计算球员的单场真实命中率 (TS%). 参数: 得分pts, 投篮出手fga, 罚球出手fta"""
    if fga == 0 and fta == 0: return 0.0
    return round((pts / (2 * (fga + 0.44 * fta))) * 100, 2)

@tool
def read_local_tactics_board(file_name: str) -> str:
    """读取本地 local_context 文件夹下的绝密战术与薪资文件"""
    file_path = os.path.join("./local_context", file_name)
    if not os.path.exists(file_path): return f"错误：未找到 {file_name}"
    with open(file_path, 'r', encoding='utf-8') as f: return f.read()

# ==========================================
# 2. 动态封装 Agent 与 数据库
# ==========================================
def create_agent():
    print("正在加载大模型与向量数据库...")
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

    # 修复核心：在函数内部定义普通逻辑函数，不加 @tool 装饰器！
    def search_scout_logic(player_name: str) -> str:
        # 1. 将 k=2 改为 k=4，扩大检索视野，确保能同时捞出多人的数据
        docs = vector_store.similarity_search(player_name, k=4)
        if not docs:
            return "本地数据库为空，无法检索。"
            
        content = "\n".join([doc.page_content for doc in docs])
        
        # 2. 删除了之前那个死板的 if player_name not in content 拦截逻辑
        # 直接把原汁原味的内容丢给大模型，让它自己去阅读判断！
        return content

    # 使用 StructuredTool 手动将普通函数转化为 AI 工具
    search_scout_reports = StructuredTool.from_function(
        func=search_scout_logic,
        name="search_scout_reports",
        description="用于检索并阅读球队内部的球探报告。当你需要了解某个球员的技术特点时调用。"
    )

    tools = [calculate_ts_percentage, read_local_tactics_board, search_scout_reports]

    # ==========================================
    # 3. 唤醒大模型 (读取安全配置)
    # ==========================================
    API_KEY = os.environ.get("ZHIPU_API_KEY") 
    if not API_KEY:
        raise ValueError("系统找不到 API Key！请检查 .env 文件。")

    BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
    
    llm = ChatOpenAI(
        api_key=API_KEY, 
        base_url=BASE_URL, 
        model="glm-4-flash", 
        temperature=0.2
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一位顶级的 NBA 总经理助理。请严格遵循以下操作规范执行任务：
        1. 依赖性原则：你的所有分析和数据必须严格基于工具调用返回的上下文。
        2. 事实拒答机制：如果你调用的工具返回“未包含该球员”等错误提示，你必须直接向用户声明，严禁动用模型的预训练知识进行编造。
        3. 逻辑一致性：确保球员姓名与特征数据精确对应。"""),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"), 
    ])

    super_agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=super_agent, tools=tools, verbose=True)