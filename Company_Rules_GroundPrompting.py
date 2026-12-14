
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

# 1. Sample documents with source metadata
documents = [
    Document(
        page_content="The office working time is 9 AM to 6 PM.",
        metadata={"source": "company_rules.pdf", "page": 1}
    ),
    Document(
        page_content="Lunch break is from 1 PM to 2 PM.",
        metadata={"source": "company_rules.pdf", "page": 2}
    ),
    Document(
        page_content="Employees must arrive at the office on time.",
        metadata={"source": "company_rules.pdf", "page": 3}
    ),
    Document(
        page_content="Employees should wear formal dress.",
        metadata={"source": "company_rules.pdf", "page": 4}
    ),
    Document(
        page_content="Sunday is the weekly holiday.",
        metadata={"source": "company_rules.pdf", "page": 5}
    )
]

# 2. Embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# 3. Create vector database
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings
)

# 4. Create retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)

# 5. Initialize LLM
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

# 6. User question
query = "Explain the company office rules and working time."

# 7. Retrieve relevant documents
results = retriever.invoke(query)

print("\nRETRIEVED DOCUMENTS")

# 8. Prepare context with citations
context = ""

for i, doc in enumerate(results, start=1):

    source = doc.metadata["source"]
    page = doc.metadata["page"]

    context += f"""
[{i}]
Content: {doc.page_content}
Source: {source}
Page: {page}
"""

    print(f"\n[{i}] {doc.page_content}")
    print(f"Source: {source}, Page: {page}")

# 9. Grounded prompt
prompt = ChatPromptTemplate.from_template("""
You are a helpful Company Rules assistant.

Answer the question using ONLY the provided context.

Rules:
1. Give a detailed answer in simple paragraphs.
2. Explain all relevant information clearly.
3. Use only the provided documents.
4. Do not add outside knowledge.
5. Include citations like [1], [2], [3].
6. Use the correct source references.
7. If information is unavailable, say:
   Information not available in the provided documents.

Context:
{context}

Question:
{question}

Provide a detailed answer with citations:
""")

# 10. Generate grounded answer
chain = prompt | llm

response = chain.invoke({
    "context": context,
    "question": query
})

print("\nGROUNDED ANSWER")
print(response.content)
