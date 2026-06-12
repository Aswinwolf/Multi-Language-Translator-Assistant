import os
os.environ["HF_HOME"] = "/tmp/huggingface"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/huggingface"
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage

# Load environment variables
load_dotenv()

# Get Gemini API key
gemini_api_key = os.getenv("GOOGLE_API_KEY")

# Initialize Gemini model
model = init_chat_model(
    "google_genai:gemini-2.5-flash",
    api_key=gemini_api_key,
)

# PDF paths
file_path1 = "./restaurant_briefing.pdf"
file_path2 = "./restaurant_menu.pdf"

# Load PDFs
loader1 = PyPDFLoader(file_path1)
loader2 = PyPDFLoader(file_path2)

docs1 = loader1.load()
docs2 = loader2.load()

# Combine documents
documents = docs1 + docs2

# Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    add_start_index=True,
)

all_splits = text_splitter.split_documents(documents)

# Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

# Create Chroma vector store
vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings,
    persist_directory="./restaurant_chroma_db",
)

# Store chunks in ChromaDB
vector_store.add_documents(documents=all_splits)


# Tool for retrieving restaurant information
@tool
def retrieve_restaurant_info(query: str) -> str:
    """
    Retrieve information about the restaurant menu,
    prices, hours, and policies.
    """

    retrieved_docs = vector_store.similarity_search(
        query,
        k=2
    )

    docs_content = ""

    for doc in retrieved_docs:
        docs_content += f"Source: {doc.metadata}\n"
        docs_content += f"Content: {doc.page_content}\n\n"

    return docs_content


# System prompt
system_prompt = SystemMessage(
    content="""
You are a helpful restaurant chatbot.

Answer customer questions about:
- Menu
- Prices
- Dietary options
- Hours
- Reservations
- Policies

Always use retrieve_restaurant_info before responding.

Keep answers short, friendly, conversational, warm, and welcoming.
"""
)

# Create agent
agent = create_agent(
    model=model,
    tools=[retrieve_restaurant_info],
    system_prompt=system_prompt
)

# User query
user_query = "What are your opening hours and do you have any vegan option?"

# Create message
message = {
    "messages": [
        HumanMessage(content=user_query)
    ]
}

# Invoke agent
result = agent.invoke(message)

# Print final response
print(result['messages'][-1].content)