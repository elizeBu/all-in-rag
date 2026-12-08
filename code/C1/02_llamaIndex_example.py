import os # 导入系统 os 模块：用来读取环境变量
from pathlib import Path #debug新增 Path 是路径工具，比直接写字符串路径更不容易出跨平台（Windows / Mac / Linux）问题
# os.environ['HF_ENDPOINT']='https://hf-mirror.com'
from dotenv import load_dotenv # 加载 .env 文件里的配置（把密钥写在 .env，不要硬编码写在代码里）

# 从 llama_index 框架导入核心组件
# VectorStoreIndex：向量索引，文档会被切成小块、转成向量存进去，用于检索
# SimpleDirectoryReader：文档加载器，可以加载文件，输出文档对象
# Settings：全局配置，统一设置大模型、Embedding 模型、分块器等
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings

# OpenAILike：兼容 OpenAI 接口格式的大模型调用器，很多中转平台都能用这个
from llama_index.llms.openai_like import OpenAILike

# HuggingFaceEmbedding：使用 HuggingFace 的嵌入模型，把文字转为向量
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# 读取项目根目录下 .env 文件的变量
load_dotenv()

## === 1. 告诉 LlamaIndex 用哪个大模型 ===
# 使用 AIHubmix
Settings.llm = OpenAILike(
    model="glm-4.7-flash-free",  # 指定平台上要调用的模型名称
    # api_key=os.getenv("DEEPSEEK_API_KEY"),  
    api_key=os.getenv("AIHUBMIX_API_KEY") or os.getenv("DEEPSEEK_API_KEY"), #debug新增 优先读取 DeepSeek 的 key，没有就尝试 AIHUBMIX 的 key
    api_base="https://aihubmix.com/v1",  # 中转服务的接口地址，符合 OpenAI 兼容格式
    is_chat_model=True  # 标记这是对话模型，LlamaIndex 会按对话的方式组织提示词
)

# Settings.llm = OpenAI(
#     model="deepseek-chat",
#     api_key=os.getenv("DEEPSEEK_API_KEY"),
#     api_base="https://api.deepseek.com"
# )

## === 2. 设置 Embedding 向量模型 ===
# BAAI/bge-small-zh-v1.5 是中文常用轻量向量模型
# 作用：把一段文字变成一串数字向量，用来算两段文字相似度，做召回
Settings.embed_model = HuggingFaceEmbedding("BAAI/bge-small-zh-v1.5")

## === 3. 构造文档路径 ===
# docs = SimpleDirectoryReader(input_files=["../../data/C1/markdown/easy-rl-chapter1.md"]).load_data()
markdown_path = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "C1"
    / "markdown"
    / "easy-rl-chapter1.md"
) #debug新增
# __file__：当前这个 python 脚本文件
# .resolve()：拿到绝对路径
# .parents[2]：往上跳两级目录，再拼接后面的 data 路径

# 加载本地markdown文件
# SimpleDirectoryReader：文档读取工具，input_files 指定要加载的单个文件
loader = SimpleDirectoryReader(input_files=[markdown_path]) #debug新增
docs = loader.load_data() #debug新增 # load_data()：读取文件内容，输出 List[Document] 文档对象列表

# ========== 4.构建向量索引（RAG 最核心一步） ==========
# from_documents 内部自动做三件事：
# 1. 把文档切分成小段（node / 节点）
# 2. 调用上面配置好的 embed_model，每一段转为向量
# 3. 在内存中建立向量索引，支持相似度检索
index = VectorStoreIndex.from_documents(docs)

# ========== 5.生成查询引擎 query_engine ==========
# query_engine：“问答入口”。你发问题，它自动：
# 1. 把你的问题转向量
# 2. 在索引里召回最相关的文档片段
# 3. 把【召回片段 + 你的问题】一起交给大模型，让模型基于材料回答
query_engine = index.as_query_engine()

# 打印当前问答引擎在用的提示词模板，方便看框架怎么包装 prompt
print(query_engine.get_prompts())

# 发起查询：向 RAG 提问，并打印模型最终回答
print(query_engine.query("文中举了哪些例子?"))
