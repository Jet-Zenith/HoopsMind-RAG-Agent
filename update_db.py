import os

# 如果国内直连大模型 API 出现网络超时，请取消下方注释并配置对应的代理端口
# PROXY_PORT = "你的代理端口" 
# os.environ['http_proxy'] = f'http://127.0.0.1:{PROXY_PORT}'
# os.environ['https_proxy'] = f'http://127.0.0.1:{PROXY_PORT}'

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def update_vector_database():
    print("1. 正在读取最新的球探报告文件...")
    # 确保路径和你的文件实际路径一致
    loader = TextLoader("./knowledge_base/scout_reports.txt", encoding="utf-8")
    documents = loader.load()

    print("2. 正在按球员切分数据...")
    # 利用文本里的 "---" 分隔符进行智能切块，确保每个球员的数据不被硬生生截断
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, 
        chunk_overlap=50,
        separators=["\n--------------------------------------------------\n", "\n\n", "\n", " ", ""]
    )
    docs = text_splitter.split_documents(documents)
    
    print(f"成功将文本切分为 {len(docs)} 个独立的球员数据块。")

    print("3. 正在加载向量转化模型 (HuggingFace)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    print("4. 正在写入 ChromaDB 向量数据库，请稍候...")
    # 这步会重新生成 chroma_db 文件夹
    vector_store = Chroma.from_documents(
        documents=docs, 
        embedding=embeddings, 
        persist_directory="./chroma_db"
    )
    
    print("数据库更新完毕")

if __name__ == "__main__":
    update_vector_database()