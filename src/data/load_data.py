from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_experimental.text_splitter import SemanticChunker 
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from pathlib import Path
import os
import sys
folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if folder not in sys.path:
   sys.path.append(folder)

from src.model.embeddings import Embeddings


def load_csv_to_vectorstore():
    current_path = Path(__file__).resolve().parent
    csv_path = current_path / "dataset" / "reddit_text-davinci-002.pdf"

    pdf = PyPDFLoader(csv_path)
    doc = pdf.load()

    chunker = SemanticChunker(
        embeddings=Embeddings,
        breakpoint_threshold_type = 'percentile',
        breakpoint_threshold_amount=95
    )

    Embeddings_vectorestore = InMemoryVectorStore(
        embedding=Embeddings 
    )

    chunked_doc = chunker.transform_documents(doc)
    vectorstore = Embeddings_vectorestore.add_documents(chunked_doc)
    retriever = Embeddings_vectorestore.as_retriever(search_type="similarity", search_kwargs={"k":4})
    print("succes")
    return retriever, vectorstore[0]
    
print(load_csv_to_vectorstore())


   
