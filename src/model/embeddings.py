from langchain_openai.embeddings import OpenAIEmbeddings 
from dotenv import load_dotenv
load_dotenv()
import os
Embeddings = OpenAIEmbeddings(
            api_key=os.getenv('OPENAI_API_KEY'),
            # model='embedding-3',       
            # base_url=os.getenv('base_url')
        )
