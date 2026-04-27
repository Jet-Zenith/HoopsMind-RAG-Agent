import os
from dotenv import load_dotenv

# 从根目录的 .env 文件加载环境变量，实现密钥隔离
load_dotenv()

# 如果国内直连大模型 API 出现网络超时，请取消下方注释并配置对应的代理端口
# PROXY_PORT = "你的代理端口" 
# os.environ['http_proxy'] = f'http://127.0.0.1:{PROXY_PORT}'
# os.environ['https_proxy'] = f'http://127.0.0.1:{PROXY_PORT}'

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

class HoopsScout:
    def __init__(self, data_path: str, api_key: str, base_url: str):
        # 1. 初始化本地词向量模型 (用于构建高维向量空间)
        print("正在加载本地词向量模型，请稍候...")
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # 2. 初始化大语言模型
        self.llm = ChatOpenAI(
            api_key=api_key, 
            base_url=base_url, 
            model="glm-4-flash", 
            temperature=0.7
        )
        
        # 3. 构建或加载本地向量数据库
        self.vector_store = self._build_vector_store(data_path)

    def _build_vector_store(self, data_path: str):
        """读取外部文件，执行文本切块，并实例化 Chroma 向量数据库"""
        loader = TextLoader(data_path, encoding='utf-8')
        docs = loader.load()
        
        # 定义切块策略
        text_splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=20)
        splits = text_splitter.split_documents(docs)
        
        # 向量化并执行本地持久化
        vector_store = Chroma.from_documents(
            documents=splits, 
            embedding=self.embeddings, 
            persist_directory="./chroma_db"
        )
        return vector_store

    def ask(self, question: str):
        """执行相似度检索并调度大模型生成答案"""
        # 设置召回阈值 k=2
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 2}) 
        
        # 设定 RAG 系统的约束 Prompt
        system_prompt = (
            "你是一个专业的篮球总经理助理和高级球探。你需要根据以下检索到的内部球探报告来回答总经理的问题。\n"
            "如果你在报告中找不到答案，请诚实地说明未收录该信息，不要进行任何脱离上下文的推测。\n"
            "----------------\n"
            "{context}"
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])
        
        # 封装 RAG 调用链
        question_answer_chain = create_stuff_documents_chain(self.llm, prompt)
        rag_chain = create_retrieval_chain(retriever, question_answer_chain)
        
        response = rag_chain.invoke({"input": question})
        return response["answer"]

# --- 测试与执行入口 ---
if __name__ == "__main__":
    # 强制从环境变量中读取敏感信息
    API_KEY = os.environ.get("ZHIPU_API_KEY")
    if not API_KEY:
        raise ValueError("系统未检测到 API Key，请检查项目根目录的 .env 文件配置。")
        
    BASE_URL = "https://open.bigmodel.cn/api/paas/v4"

    scout = HoopsScout(
        data_path="./knowledge_base/scout_reports.txt",
        api_key=API_KEY,
        base_url=BASE_URL
    )
    
    print("\n🏀 金牌球探系统已上线！\n")
    # 针对已扩充的知识库提出测试问题
    question = "我们需要引进一名球员来打跑轰战术，结合现有的球探报告，谁比较合适？为什么？"
    print(f"总经理提问：{question}\n")
    
    answer = scout.ask(question)
    print(f"球探报告：\n{answer}")