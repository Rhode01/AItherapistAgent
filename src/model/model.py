import os
from langchain_openai import ChatOpenAI

client =  ChatOpenAI(
    # base_url=os.getenv("base_url"),
    # api_key=os.getenv("ZHIPUAI_API_KEY"),
    # model='gml-4.5',
    temperature=0.8,
    streaming=True
)
