import os

from langchain.chains import ConversationalRetrievalChain
from langchain_core.prompts import ChatPromptTemplate

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores.faiss import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from config import *


class LocalRAGSystem:

    def __init__(self):
        self.documents = []
        self.vector_store = None
        self.embeddings = None
        self.llm = None
        self.qa_chain = None
        self.prompt_template = ChatPromptTemplate.from_template("""Answer the following question based only on the provided context:
<context>
{context}
</context>
Question: {input}""")

    def load_documents(self, pdf_path):
        """
        Load and parse the PDF documents.
        """
        try:
            if not os.path.exists(pdf_path):
                return None
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()
            self.documents.extend(documents)
            print(f"[INFO]: Loaded {len(documents)} pages.")
        except Exception as e:
            print(f"Error loading {pdf_path}: {e}")

        return 0

    def split_documents(self, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
        """
        Split documents into chunks.
        """
        try:
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
            self.document_chunks = text_splitter.split_documents(
                self.documents)
        except Exception as e:
            print(f"Error splitting documents: {e}")
            raise

    def setup_embeddings(self, model_name=TOKENIZER_MODEL):
        """
        Set up the embedding model.
        """
        try:
            self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
        except Exception as e:
            print(f"Error setting up embeddings: {e}")
            raise

    def create_vector_store(self):
        """
        Create a vector store from the document chunks.
        """
        try:
            self.vector_store = FAISS.from_documents(
                self.document_chunks, self.embeddings)
        except Exception as e:
            print(f"Error creating vector store: {e}")
            raise

    def setup_local_llm(self, model_id, device="cpu"):
        """
        Set up a local LLM using Hugging Face.
        """
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForCausalLM.from_pretrained(
                model_id, device_map=device)

            pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=MAX_NEW_TOKENS,
                return_full_text=False
            )

            self.llm = HuggingFacePipeline(pipeline=pipe)
            print(f"[INFO]: LLM  {model_id} is serving")
        except Exception as e:
            print(f"Error setting up local LLM: {e}")
            raise

    def setup_qa_chain(self, k=K):
        """
        Create a QA chain using the vector store and LLM.
        """
        try:

            self.qa_chain = ConversationalRetrievalChain.from_llm(
                llm=self.llm,
                retriever=self.vector_store.as_retriever(
                    search_kwargs={"k": k}),
                chain_type="stuff"
            )

        except Exception as e:
            print(f"Error setting up QA chain: {e}")
            raise

    def answer_question(self, question, chat_history):
        """
        Answer a question using the RAG system.
        """
        try:
            response = self.qa_chain.invoke(
                {"question": question, "chat_history": chat_history})
            answer = response['answer']

            print(f"Q: {question}\nA: {answer}")
            return answer
        except Exception as e:
            print(f"Error answering question: {e}")
            raise

    def run_setup(self, pdf_path, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, model_id=LLM_MODEL, k=K):
        """
        Run the complete setup process.
        """
        try:
            status = self.load_documents(pdf_path)
            if status is None:
                return
            self.split_documents(chunk_size=chunk_size,
                                 chunk_overlap=chunk_overlap)
            self.setup_embeddings()
            self.create_vector_store()
            self.setup_local_llm(model_id=model_id)
            self.setup_qa_chain(k=k)
            print("[INFO]: RAG system is ready to use!")
        except Exception as e:
            print(f"Error during setup: {e}")
            raise

    def load_pdf_start(self, file_name):
        """
        Handles PDF file upload and processing.
        """

        if file_name is None:
            return "Please upload a file."

        try:
            self.run_setup(file_name)
            return "Document processed successfully. You can now ask questions about it!"
        except Exception as e:
            print(f"An error occurred: {e}")
            return f"An error occurred while processing the document: {e}"

    def chat(self, message, history):
        """
        Main chat function for the Gradio interface.
        """

        # Check if a document has been uploaded and processed
        if not self.qa_chain:
            yield "Please upload a document first by clicking the 'Upload PDF' button."
            return

        formatted_history = []

        length_of_history = len(history)
        count = 0
        for i in range(min(CHAT_HISTORY, (length_of_history//2))):
            one_turn = []
            one_turn.append(
                "{}".format(history[count]["content"]))
            one_turn.append(
                "{}".format(history[count+1]["content"]))
            formatted_history.append(tuple(one_turn))
            count += 2

        history = tuple(formatted_history)

        response = self.answer_question(message, history)

        yield response
