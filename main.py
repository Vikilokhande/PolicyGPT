from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

from dotenv import load_dotenv
import os
import time

load_dotenv()

app = FastAPI()

# CORS
app.add_middleware(

    CORSMiddleware,

    allow_origins=["*"],

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"]

)

print("Loading policies...")

loader = DirectoryLoader(

    "policies",

    glob="*.pdf",

    loader_cls=PyPDFLoader

)

documents = loader.load()

splitter = RecursiveCharacterTextSplitter(

    chunk_size=800,

    chunk_overlap=120

)

chunks = splitter.split_documents(documents)

for chunk in chunks:

    source = chunk.metadata["source"]

    if "HR" in source:

        chunk.metadata["access"]="employee"

    elif "IT" in source:

        chunk.metadata["access"]="employee"

    elif "Leave" in source:

        chunk.metadata["access"]="employee"

    elif "Security" in source:

        chunk.metadata["access"]="management"


embeddings = HuggingFaceEmbeddings(

    model_name="sentence-transformers/all-MiniLM-L6-v2"

)


# VECTOR DB

if os.path.exists("vector_db"):

    vector_db = Chroma(

        persist_directory="vector_db",

        embedding_function=embeddings

    )

else:

    vector_db = Chroma.from_documents(

        chunks,

        embeddings,

        persist_directory="vector_db"

    )


llm = ChatOpenAI(

    model="meta-llama/llama-3-8b-instruct",

    temperature=0,

    api_key=os.getenv("OPENAI_API_KEY"),

    base_url=os.getenv("OPENAI_API_BASE")

)


template = """

You are a company policy assistant.

Answer only using policy context.

If not found say:
Not found in company policy.

Context:
{context}

Question:
{question}

Answer:

"""

prompt = PromptTemplate(

    template=template,

    input_variables=["context","question"]

)


class Query(BaseModel):

    question: Optional[str] = ""

    role: Optional[str] = "employee"


@app.get("/")

def home():

    return {"status":"running"}


@app.post("/ask")

def ask(data:Query):

    retriever = vector_db.as_retriever(

        search_kwargs={

            "k":3,

            "filter":{

                "access":data.role

            }

        }

    )

    docs = retriever.invoke(data.question)

    if not docs:

        return {"answer":"Access restricted"}


    context=""

    for d in docs:

        context+=d.page_content+"\n"


    final_prompt = prompt.format(

        context=context,

        question=data.question

    )


    def stream():

        response = llm.stream(final_prompt)

        for chunk in response:

            if chunk.content:

                yield chunk.content
                time.sleep(0.01)


    return StreamingResponse(

        stream(),

        media_type="text/plain"

    )


# SOURCE API

@app.post("/sources")

def sources(data:Query):

    retriever = vector_db.as_retriever(

        search_kwargs={

            "k":3,

            "filter":{

                "access":data.role

            }

        }

    )

    docs = retriever.invoke(data.question)

    return {

        "sources":list(set(

            d.metadata.get("source")

            for d in docs

        ))

    }


# ADMIN UPLOAD

@app.post("/upload")

async def upload(file:UploadFile=File(...)):

    path=f"policies/{file.filename}"

    with open(path,"wb") as f:

        f.write(await file.read())

    return {"status":"uploaded"}