
import streamlit as st

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate


# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Company Rules Assistant",
    page_icon="🏢",
    layout="wide"
)


# --------------------------------
# 2. CUSTOM UI / UX DESIGN
# --------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F4F7F6;
}

/* All headings */
h1, h2, h3, h4 {
    color: #173B32 !important;
}

/* Normal text */
p, li, label, span {
    color: #263A33;
}

/* Main title */
.main-title {
    color: #173B32 !important;
    font-size: 36px;
    font-weight: bold;
}

/* Subtitle */
.sub-title {
    color: #52665D !important;
    font-size: 17px;
}

/* Input label */
.stTextInput label {
    color: #173B32 !important;
    font-weight: bold;
}

/* Input box */
.stTextInput input {
    color: #172B24 !important;
    background-color: #FFFFFF !important;
    border: 1px solid #AABBB2 !important;
    border-radius: 10px;
}

/* Input placeholder */
.stTextInput input::placeholder {
    color: #77877F !important;
}

/* Button */
.stButton button {
    background-color: #173B32 !important;
    color: #FFFFFF !important;
    border-radius: 10px;
    border: none;
    font-weight: bold;
}

/* Button hover */
.stButton button:hover {
    background-color: #285B4B !important;
    color: #FFFFFF !important;
}

/* Success message */
.stAlert p {
    color: #14532D !important;
}

/* Answer section */
.answer-box {
    background-color: #FFFFFF;
    color: #172B24;
    padding: 22px;
    border-radius: 12px;
    border-left: 5px solid #173B32;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #E5EFEA;
}

/* Sidebar text */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2 {
    color: #173B32 !important;
}

/* Expander */
[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid #D4E1DA;
    border-radius: 10px;
}

[data-testid="stExpander"] summary {
    color: #173B32 !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# 3. HEADER
# --------------------------------

st.markdown(
    '<div class="main-title">🏢 Company Rules Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'AI-powered assistant for company policies and working rules.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------
# 4. SAMPLE DOCUMENTS
# --------------------------------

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


# --------------------------------
# 5. CREATE VECTOR DATABASE
# --------------------------------

@st.cache_resource
def create_vectorstore():

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="company_rules_ui"
    )

    return vectorstore


vectorstore = create_vectorstore()


# --------------------------------
# 6. CREATE RETRIEVER
# --------------------------------

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)


# --------------------------------
# 7. INITIALIZE OLLAMA LLM
# --------------------------------

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# --------------------------------
# 8. GROUNDED PROMPT
# --------------------------------

prompt = ChatPromptTemplate.from_template("""
You are a helpful Company Rules assistant.

Answer the question using ONLY the provided context.

Rules:
1. Explain clearly in simple English.
2. Give a detailed answer.
3. Do not add outside information.
4. Include citations like [1], [2], [3].
5. Use the correct source references.
6. If information is missing, say:
   Information not available in the provided documents.

Context:
{context}

Question:
{question}

Answer:
""")

chain = prompt | llm


# --------------------------------
# 9. SIDEBAR
# --------------------------------

with st.sidebar:

    st.title("🏢 Company Assistant")

    st.write("Ask questions about:")

    st.markdown("""
    - Office working hours
    - Lunch break
    - Attendance rules
    - Dress code
    - Weekly holidays
    """)

    st.divider()

    st.subheader("Technologies")

    st.write("🐍 Python")
    st.write("🦜 LangChain")
    st.write("🗄️ ChromaDB")
    st.write("🤖 Ollama")
    st.write("🎨 Streamlit")

    st.divider()

    st.caption("Company Knowledge Assistant")


# --------------------------------
# 10. USER QUESTION
# --------------------------------

st.subheader("💬 Ask Your Question")

query = st.text_input(
    "Enter your question",
    placeholder="Example: What is the timing of the office?"
)

ask = st.button(
    "Get Answer",
    use_container_width=True
)


# --------------------------------
# 11. GENERATE ANSWER
# --------------------------------

if ask:

    if query.strip():

        with st.spinner("Searching company documents..."):

            results = retriever.invoke(query)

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

            response = chain.invoke({
                "context": context,
                "question": query
            })

        # Success message
        st.success("Answer generated successfully!")

        # Display answer
        st.markdown("### 📌 Grounded Answer")

        with st.container(border=True):

            st.markdown(response.content)

        # Display retrieved documents
        st.markdown("### 📚 Retrieved Documents")

        for i, doc in enumerate(results, start=1):

            with st.expander(f"📄 Document {i}"):

                st.write(doc.page_content)

                st.caption(
                    f"Source: {doc.metadata['source']} | "
                    f"Page: {doc.metadata['page']}"
                )

    else:

        st.warning("Please enter a question.")


# --------------------------------
# 12. FOOTER
# --------------------------------

st.divider()

st.caption(
    "Company Rules Assistant | Powered by RAG, LangChain and Ollama"
)
