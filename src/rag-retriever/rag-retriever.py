

# -----------------------------------
# 1) install and restart
# -----------------------------------
%pip install -U \
  "mlflow>=2.14" \
  "langchain==0.3.19" \
  "langchain-openai==0.3.2" "openai>=1,<2" \
  "databricks-langchain==0.4.2" \
  "databricks-vectorsearch==0.56" \
  "databricks-sdk"

dbutils.library.restartPython()

# -----------------------------------
# 2) define retriever function
# The configuration sets up a Databricks‑based RAG chatbot: it defines which vector search index, 
# embedding model, chat model, and retrieval parameters (Top‑K, token limits) the system will use.
#
# The retriever connects to Databricks Vector Search: it embeds user queries, searches a specified 
# vector index, and returns the most relevant text chunks to use as context.
#
# The prompt defines the question‑answering contract: it instructs the LLM to answer a user’s 
# question using retrieved context, while allowing additional general knowledge if needed.
# -----------------------------------
VECTOR_SEARCH_ENDPOINT = "vector_search_endpoint"
VECTOR_INDEX_NAME      = "dfa_dev_reporting_insights.chris_rag_embeddings.vm_mapping1_index"
EMBEDDING_ENDPOINT     = "gte-large-en"
CHAT_ENDPOINT          = "gpt-4o"
TOP_K                  = 15
TEXT_COL               = "text"
MAX_TOKENS             = 1024

from databricks.vector_search.client import VectorSearchClient
from langchain.chat_models import ChatDatabricks
from langchain.embeddings import DatabricksEmbeddings
from langchain.vectorstores import DatabricksVectorSearch
from langchain.prompts import PromptTemplate

def build_retriever():
    vsc = VectorSearchClient()
    index = vsc.get_index(endpoint_name=VECTOR_SEARCH_ENDPOINT,
                          index_name=VECTOR_INDEX_NAME)
    vectorstore = DatabricksVectorSearch(
        index=index, text_column=TEXT_COL,
        embedding=DatabricksEmbeddings(endpoint=EMBEDDING_ENDPOINT)
    )
    return vectorstore.as_retriever(search_kwargs={"k": TOP_K})

PROMPT = PromptTemplate(
    template=(
        "You are a helpful assistant. Use the provided context and "
        "supplement your response with your own knowledge if required.\n"
        "Context: {context}\n"
        "Question: {question}\n"
        "Answer:\n"
    ),
    input_variables=["context", "question"],
)

# -----------------------------------
# 3) build retriever call class
# The function builds a “retriever” for a RAG chatbot: it connects to a Databricks Vector Search index 
# and returns a component that can fetch the top‑K most relevant text snippets for any user question.
#
# The prompt defines how the LLM should answer: it tells the model to use the retrieved snippets as context 
# when responding to the user’s question, and to optionally add general knowledge if the context isn’t enough.
# -----------------------------------
import mlflow
import pandas as pd
from typing import List, Dict, Any

from langchain.chains import RetrievalQA

class RAGPyFunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        # Rebuild LLM + retriever at load time
        self.llm = ChatDatabricks(endpoint=CHAT_ENDPOINT, max_tokens=MAX_TOKENS)
        self.retriever = build_retriever()

        # Build a RetrievalQA chain in-memory (no YAML serialization)
        self.chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.retriever,
            chain_type_kwargs={"prompt": PROMPT}
        )

    def predict(self, context, model_input: List[Dict[str, Any]]):
        """
        Expect a list like: [{"query": "..."}, ...]
        Return a list of dicts with the chain's result payload.
        """
        outputs = []
        for row in model_input:
            q = row["query"]
            res = self.chain.invoke({"query": q})
            outputs.append(res)
        return outputs

# -----------------------------------
# 4) package RAG model as an MLflow model
# It configures and registers a RAG model in Unity Catalog via MLflow: it sets the Vector Search index, 
# embedding endpoint, chat endpoint, and a UC model name, then points MLflow at the UC model registry.
#
# It logs a custom PyFunc “wrapper” model that implements the RAG logic: using mlflow.pyfunc.log_model(...), 
# it packages your RAGPyFunc() code as a deployable model artifact, along with an input/output signature and an 
# example so it can be validated and served consistently.
#
# It pins the runtime dependencies needed to run the model: pip_requirements ensures that when the 
# model is loaded/served later, it has the right MLflow/LangChain/Databricks libraries available.
#
# It explicitly declares Databricks resource dependencies the model needs at runtime: the resources=[ ... ] 
# block tells MLflow/Databricks that the model depends on:
# -- a specific Vector Search index (for retrieval),
# -- a chat serving endpoint (the LLM),
# -- an embedding serving endpoint (to embed queries),
# so deployments know what external Databricks assets must be accessible.
# -----------------------------------
VECTOR_SEARCH_ENDPOINT = "vector_search_endpoint"
VECTOR_INDEX_NAME      = "dfa_dev_reporting_insights.chris_rag_embeddings.vm_mapping1_index"
EMBEDDING_ENDPOINT     = "gte-large-en"     # Databricks embedding endpoint *name*
CHAT_ENDPOINT          = "gpt-4o"           # Databricks chat endpoint *name*
MODEL_NAME             = "dfa_dev_reporting_insights.chris_rag_models.vmmapping_chatbot_model"

mlflow.set_registry_uri("databricks-uc")  # UC registry

# Example input/output signature for PyFunc; tweak as needed
example = {"query": "What is the arrangement table?"}
sig = infer_signature([example], [{"result": "answer text"}])

with mlflow.start_run(run_name="rag_with_resources") as run:
    model_info = mlflow.pyfunc.log_model(
        artifact_path="model",
        python_model=RAGPyFunc(),          # or use `lc_model=rag_chain` with mlflow.langchain.log_model
        registered_model_name=MODEL_NAME,
        pip_requirements=[
            "mlflow>=2.14",
            "langchain==0.3.19",
            #"langchain-community==0.3.19",
            "langchain-openai==0.3.2",
            "openai>=1,<2",
            "databricks-langchain==0.4.2",
            "databricks-vectorsearch==0.56",
            "databricks-sdk",
        ],
        input_example=[example],
        signature=sig,
        # --- NEW: declare Databricks resource dependencies explicitly ---
        resources=[
            DatabricksVectorSearchIndex(index_name=VECTOR_INDEX_NAME),
            DatabricksServingEndpoint(endpoint_name=CHAT_ENDPOINT),        # chat LLM endpoint
            DatabricksServingEndpoint(endpoint_name=EMBEDDING_ENDPOINT),   # embeddings endpoint
            # If you want user-on-behalf behavior for any resource, you can do:
            # DatabricksVectorSearchIndex(name=VECTOR_INDEX_NAME, on_behalf_of_user=True),
        ],
    )

# -----------------------------------
# 5) Load model and test
# -----------------------------------
loaded = mlflow.pyfunc.load_model(model_info.model_uri)
print(loaded.predict([example]))
