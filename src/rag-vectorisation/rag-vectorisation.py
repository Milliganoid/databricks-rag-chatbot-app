
# Databricks notebook cell

# Install once per cluster (or bake into cluster init script / UC volume mirror)
#%pip install -U sentence-transformers openpyxl
%pip install openpyxl
%pip install sentence-transformers==5.1.2
dbutils.library.restartPython()

import pandas as pd
from sentence_transformers import SentenceTransformer
from pyspark.sql import functions as F
from pyspark.sql import types as T

# ----------------------------
# 1) Configure paths & names
# ----------------------------
CATALOG = "inner_catalog_test"         # e.g., data_hub
SCHEMA = "inner_schema_test"           # e.g., analytics
VOLUME = "rag_testing1"           # e.g., sandbox
EXCEL_FILE = "Conformed-Zone-Mapping.xlsx"      # Excel file name in the volume
TARGET_TABLE = "excel_embeddings"  # UC table to create
TARGET_CATALOG = "dfa_dev_reporting_insights"
TARGET_SCHEMA = "chris_rag_embeddings"

# UC Volume (FUSE) path; Databricks can read it like a local file
excel_path = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/{EXCEL_FILE}"

# -----------------------------------
# 2) Load Excel (all sheets supported)
# -----------------------------------
# sheet_name=None -> dict of {sheet_name: DataFrame}
sheets = pd.read_excel(excel_path, sheet_name=None, engine="openpyxl")

# Combine sheets and keep the sheet name
pdf = pd.concat(
    [df.assign(__sheet__=name) for name, df in sheets.items()],
    ignore_index=True
)

# ------------------------------------------
# 3) Build a text field to embed per each row
# ------------------------------------------
# Choose columns to embed: by default, all string-like columns.
# You can hard-code a list, e.g.: text_cols = ["title", "description"]
text_cols = [c for c in pdf.columns if pdf[c].dtype == "object" and c != "__sheet__"]
if not text_cols:
    # Fallback: convert everything to string
    text_cols = [c for c in pdf.columns if c != "__sheet__"]

pdf["text"] = pdf[text_cols].astype(str).agg(" | ".join, axis=1)
pdf["id"] = (pdf.index + 1).astype(str)  # simple string id

# Optional: chunk long text (keeps vector quality for very long cells)
def chunk_text(t, max_chars=4000):
    return [t[i:i+max_chars] for i in range(0, len(t), max_chars)] if len(t) > max_chars else [t]

rows = []
for rid, t in zip(pdf["id"], pdf["text"]):
    for part_idx, part in enumerate(chunk_text(t)):
        rows.append({"id": f"{rid}_{part_idx}", "text": part})

pdf2 = pd.DataFrame(rows)

# -----------------------------------
# 4) Generate embeddings (batch-safe)
# -----------------------------------
model_name = "all-MiniLM-L6-v2"  # dim=384
model = SentenceTransformer("all-MiniLM-L6-v2", token=False)

embs = model.encode(
    pdf2["text"].tolist(),
    batch_size=64,
    convert_to_numpy=True,
    show_progress_bar=True
)

# Attach embeddings
pdf2["embedding"] = [vec.astype("float32").tolist() for vec in embs]
embedding_dim = embs.shape[1]

# --------------------------------------------
# 5) Save a Delta table in Unity Catalog (UC)
# --------------------------------------------
# Create catalog/schema if needed
spark.sql(f"CREATE CATALOG IF NOT EXISTS {TARGET_CATALOG}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {TARGET_CATALOG}.{TARGET_SCHEMA}")

# Convert to Spark and write as managed UC table
spark_df = spark.createDataFrame(pdf2)  # id STRING, text STRING, embedding ARRAY<FLOAT>

# Overwrite for idempotency; change to 'append' if needed
spark_df.write.mode("overwrite").saveAsTable(f"{TARGET_CATALOG}.{TARGET_SCHEMA}.{TARGET_TABLE}")

print(f"Wrote embeddings to {TARGET_CATALOG}.{TARGET_SCHEMA}.{TARGET_TABLE} (dim={embedding_dim})")
