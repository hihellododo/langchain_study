import os
from dotenv import load_dotenv

load_dotenv()
# print(f"[API KEY]\n {os.environ['OPENAI_API_KEY']}") # 성공 

# ===== 1️⃣ PDF 로드 =====
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("data/sinhanlife_insurance.pdf")
ori_documents = loader.load()
documents = [doc for doc in ori_documents if doc.page_content.strip() != ""] # 빈 페이지 제거
documents = ori_documents[29:30]

print(f"사용 문서 개수: {len(ori_documents)}")
# print(f"첫 번째 문서 내용:\n{documents[0].page_content[:500]}")

# ===== 2️⃣ 텍스트 분할 =====
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
split_docs = text_splitter.split_documents(documents)

print(f"분할된 문서 개수: {len(split_docs)}")

# ===== 3️⃣ 임베딩 생성 =====
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# ===== 4️⃣ FAISS 벡터 저장 =====
from langchain_community.vectorstores import FAISS

vectorstore = FAISS.from_documents(split_docs, embeddings)
print("벡터 저장 완료!")

# ===== 5️⃣ Retriever 생성 ===== 검색기 생성 
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ===== 6️⃣ LLM 연결 =====
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")
print("LLM 연결 완료!")

# ===== 7️⃣ RetrievalQAChain 생성 =====
from langchain.chains import RetrievalQA
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever
)

# ===== 8️⃣ 질문 =====
query = "이 문서의 핵심 내용을 요약해줘."

response = qa_chain.invoke(query)

print("\n📌 질문:", query)
print("\n✅ 답변:")
print(response["result"])
