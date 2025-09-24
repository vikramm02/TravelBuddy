import os #To access the working directories

from dotenv import load_dotenv  #To load the env files storing API key
import streamlit as st  #To build the user interface
from langchain_community.document_loaders import UnstructuredPDFLoader  #To read pdf file and extract text from it
from langchain_text_splitters.character import CharacterTextSplitter   #To divide data into smaller chunks
from langchain_community.vectorstores import FAISS  #Facebook AI similarity search
from langchain_community.embeddings import HuggingFaceEmbeddings  #To convert text into vector embeddings
from langchain_groq import ChatGroq #To access the Llama 3.0 or other llm models using groq
from langchain.memory import ConversationBufferMemory #To store the previous prompts(for a conversation like feel)
from langchain.chains import ConversationalRetrievalChain #Chain used for single question answering


#load environment variables
load_dotenv()

working_dir = os.path.dirname(os.path.abspath(__file__)) #Working directory is where the main.py file is stored




#WORKING OF THE MODEL


def load_document(file_path):  #Read the text, extract the data and store in a document format
    loader = UnstructuredPDFLoader(file_path)
    documents = loader.load()
    return documents

def setup_vectorstore(documents):
    embeddings = HuggingFaceEmbeddings() #vector embedding model is HuggingFace
    text_splitter = CharacterTextSplitter( #Configuration for spliting data into chunks
        separator="/n",
        chunk_size=1000,
        chunk_overlap=200
    )
    doc_chunks = text_splitter.split_documents(documents) #creating chunk of the data
    vectorstore = FAISS.from_documents(doc_chunks, embeddings) #Storing the chunks in the FAISS model using the vetor embedding model
    return vectorstore

def create_chain(vectorstore):
    llm = ChatGroq(        
        model="llama-3.1-70b-versatile", #specifying the LLM model (ie-llama-3.1)
        temperature=0.9        #setting the randomness of the answers(=0 the answers will be repeated)
    )
    retriever = vectorstore.as_retriever()
    memory = ConversationBufferMemory( #To store the chat history
        llm=llm,
        output_key="answer",
        memory_key="chat_history",
        return_messages=True
    )
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        chain_type="map_reduce",
        memory=memory,
        verbose=True
    )
    return chain




#BUILDING THE USER INTERFACE USING STREAMLIT


st.set_page_config( #setting the page title and header
    page_title="TravelBuddy",
    page_icon="s",
    layout="wide"
)
st.title("ASK YOUR TRAVEL RELATED QUERIES HERE")

# Initialize the chat history in streamlit session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [] # Storing chat history in form of a list

uploaded_file = st.file_uploader(label="Upload your pdf file", type=["pdf"])

if uploaded_file:  #Runs after a file is uploaded
    file_path = f"{working_dir}/{uploaded_file.name}" #Save file in the working directory
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())


    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = setup_vectorstore(load_document(file_path))

    if "conversation_chain" not in st.session_state:
        st.session_state.conversation_chain = create_chain(st.session_state.vectorstore)

for message in st.session_state.chat_history: #Using for loop to include all the previous prompts
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


user_input = st.chat_input("Ask Llama...")


if user_input:
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    with st.chat_message("user"): #To display the user messages(user)
        st.markdown(user_input)


    with st.chat_message("assistant"): #To display the bot responses(assistant)
        response = st.session_state.conversation_chain({"question": user_input})
        assistant_response = response["answer"]
        st.markdown(assistant_response)
        st.session_state.chat_history.append({"role": "assistant", "content": assistant_response})
