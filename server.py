import chromadb
import pandas as pd
import numpy as np
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from chromadb.utils import embedding_functions
from langchain_text_splitters  import RecursiveCharacterTextSplitter

app = FastAPI(title="VectorDB API")

chromaClient = chromadb.PersistentClient(path="./chroma")

embeddingFunction = embedding_functions.DefaultEmbeddingFunction()
collectionName = "documents"
collection = chromaClient.get_or_create_collection(
    name=collectionName,
    embedding_function=embeddingFunction,
     # define the distance metric to use when comparing vectors in this collection
    metadata={"hnsw:space": "cosine"}
)

class TextInput(BaseModel):
    text: str

@app.post("/add_data")
def AddData(data: TextInput):
    try:
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        chunks = splitter.create_documents([data.text])

        batch_size = 1000
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            collection.add(
                ids=[f"doc_{i+j}" for j in range(len(batch))],
                documents=[chunk.page_content for chunk in batch],
                metadatas=[{"chunk_index": i+j, "length": len(chunk.page_content)} for j, chunk in enumerate(batch)],
            )

        return {"message": f"Saved {len(chunks)} chunks into VectorDB."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search_vector_db")
def VectorDBSearch(data: TextInput, num_results: int = 5):
    try:
        results = collection.query(
            query_texts=[data.text],
            n_results=num_results
        )

        print("Search Results:", results)
        retrieved_docs = results['documents'][0]
        return {"retrieved_documents": retrieved_docs}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))