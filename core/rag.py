import os
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever

import chromadb
from dotenv import load_dotenv

load_dotenv()


class RAGPipeline:
    def __init__(
        self,
        documents_path: str = "data/documents",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        temperature: float = 0.0
    ):
        self.documents_path = documents_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.temperature = temperature

        # Initialize OpenAI embedding model
        self.embedding = OpenAIEmbeddings(model=self.embedding_model)

        # Initialize OpenAI LLM
        self.llm = ChatOpenAI( model=self.llm_model, temperature=self.temperature )

        # Initialize placeholders for documents and vectorstore
        self.vectorstore = None
        self.documents = []

    def load_documents(self) -> List[Document]:
        """ Load documents from the specified path. """
        documents = []

        # Check documents path exists
        if not os.path.exists(self.documents_path):
            raise FileNotFoundError(
                f"Documents path '{self.documents_path}' does not exist.")

        for filename in os.listdir(self.documents_path):
            if filename.endswith(".txt"):
                file_path = os.path.join(self.documents_path, filename)

                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                doc = Document(
                    page_content=content,
                    metadata={
                        "source": filename,
                        "file_path": file_path
                    }
                )
                documents.append(doc)

        print(f"Loaded {len(documents)} documents from {self.documents_path}")

        self.documents = documents
        return documents
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """ Split documents into smaller chunks. """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

        # Split documents and keep metadata
        chunks = text_splitter.split_documents(documents)
        print(f"Split {len(documents)} documents into {len(chunks)} chunks")
        return chunks
    
    def create_vectorstore(self, chunks: List[Document]):
        """ Create vector store and hybrid retrieval system.
        
        This creates:
        1. Chroma vector store (for semantic/vector search)
        2. BM25 retriever (for keyword search)
        3. Ensemble retriever (combines both with equal weights)
        """
        # Create Chroma vector store
        # This converts chunks to embeddings and stores them
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embedding,
            collection_name="evalops_collection"
        )

        # Create BM25 retriever for keyword search
        self.bm25_retriever = BM25Retriever.from_documents(chunks)
        self.bm25_retriever.k = 3  # Return top 3 results

        # Create vector retriever
        self.vector_retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": 3}  # Return top 3 results
        )

        # Create hybrid retriever (combines both)
        self.hybrid_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.vector_retriever],
            weights=[0.5, 0.5]  # Equal weight to keyword and semantic search
        )
        
        print(f"Created hybrid retrieval system with {len(chunks)} chunks")

    def retrieve(self, query: str, k: int = 3) -> List[Document]:
        """ Retrieve relevant documents for a given query using the hybrid retriever. 
        Uses the hybrid retriever (BM25 + Vector search combined).

        Args:
            query: The question/query to search for
            k: Number of chunks to retrieve (default: 3)
        """

        if self.hybrid_retriever is None:
            raise ValueError("Retrieval system not initialized. Please create vectorstore first.")
        
        # Use the hybrid retriever to get relevant chunks
        retrieved_docs = self.hybrid_retriever.invoke(query)

        # Limit to k results (hybrid retriever might return more)
        retrieved_docs = retrieved_docs[:k]  
        return retrieved_docs
    
    def generate_answer(self, query: str, retrieved_docs: List[Document]) -> Dict:
        """
        Generate an answer using the LLM based on retrieved context.
        
        Args:
            query: The user's question
            retrieved_docs: List of relevant document chunks
            
        Returns:
            Dictionary containing:
                - answer: The LLM's response
                - context: The retrieved chunks used
                - sources: List of source documents
        """
        if not retrieved_docs:
            return {
                "answer": "I couldn't find relevant information to answer your question.",
                "context": [],
                "sources": []
            }
        
        # Format context from retrieved documents
        context_text = "\n\n".join([
            f"Document {i+1} (from {doc.metadata.get('source', 'unknown')}):\n{doc.page_content}"
            for i, doc in enumerate(retrieved_docs)
        ])

        # Create prompt template
        prompt_template = ChatPromptTemplate.from_template(""" You are a helpful customer service  assistant. Answer the question based ONLY on the provided context.
         
        If the context doesn't contain enough information to answer the question, say so.
        
        Context:
        {context}
                                                           
        Question: {question}
                                                           
        Answer (be concise and to the point):""")

        # Format the prompt
        prompt = prompt_template.format(context=context_text, question=query)

        # Generate answer using the LLM
        response = self.llm.invoke(prompt)

        # Extract answer text 
        answer = response.content if hasattr(response, 'content') else str(response)

        # Get unique sources
        sources = list(set([doc.metadata.get('source', 'unknown') for doc in retrieved_docs]))

        return {
            "answer": answer,
            "context": retrieved_docs,
            "sources": sources
        }
    
    def initialize(self):
        """ Full initialization pipeline: load, split, creates embeddings, vectorstore, and sets up hybrid retrieval. """

        docs = self.load_documents()

        chunks = self.split_documents(docs)

        self.create_vectorstore(chunks)

        print("RAG pipeline initialized successfully!")

