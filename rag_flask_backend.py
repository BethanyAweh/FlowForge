# rag_flask_backend.py
# Watsonx AI RAG Backend with Flask API

import http.client
import json
import numpy as np
from flask import Flask, request, jsonify
from langchain_text_splitters import RecursiveCharacterTextSplitter

# -------------------------------
# 1️⃣ Dataset & text splitting
# -------------------------------
sample_text = """
Hackathon Project:
- Deadline: March 5, 2026
- Goal: Build a RAG-based AI assistant using Watsonx AI
- Roles: UI, LLM, Skill agent
- Notes: UI handles interface, Skill handles API calls
- Deliverables: Demo backend with RAG retrieval
"""

splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=30)
chunks = splitter.split_text(sample_text)

# -------------------------------
# 2️⃣ Watsonx API settings
# -------------------------------
region_code = "eu-de"
iam_token = "eyJraWQiOiIyMDE5MDcyNCIsImFsZyI6IlJTMjU2In0.eyJpYW1faWQiOiJJQk1pZC02OTgwMDFFUEswIiwiaWQiOiJJQk1pZC02OTgwMDFFUEswIiwicmVhbG1pZGciOiI... (TRUNCATED FOR BREVITY, USE YOUR FULL TOKEN)"
instance_id = "855ddd21-10f2-40d2-bb7e-2c6b8502f31b"

def get_watsonx_embeddings(text_list):
    conn = http.client.HTTPSConnection(f"api.{region_code}.watson-orchestrate.cloud.ibm.com")
    headers = {
        'Authorization': f"Bearer {iam_token}",
        'accept': "application/json",
        'Content-Type': 'application/json'
    }
    payload = json.dumps({"input": text_list})
    conn.request("POST", f"/instances/{instance_id}/v1/embeddings", body=payload, headers=headers)
    res = conn.getresponse()
    data = res.read().decode("utf-8")
    try:
        response = json.loads(data)
        return [item["embedding"] for item in response["data"]]
    except:
        print("Watsonx API call failed, using simulated embeddings")
        return [np.random.rand(512).tolist() for _ in text_list]

# Generate embeddings
embeddings = get_watsonx_embeddings(chunks)
vector_db = [{"chunk": c, "embedding": e} for c, e in zip(chunks, embeddings)]

# -------------------------------
# 3️⃣ RAG retrieval function
# -------------------------------
def retrieve(query):
    query_embedding = get_watsonx_embeddings([query])[0]
    def cosine_sim(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    similarities = [cosine_sim(query_embedding, v["embedding"]) for v in vector_db]
    best_index = int(np.argmax(similarities))
    return vector_db[best_index]["chunk"]

# -------------------------------
# 4️⃣ Flask app
# -------------------------------
app = Flask(__name__)

@app.route("/query", methods=["GET"])
def query_endpoint():
    user_query = request.args.get("text", "")
    if not user_query:
        return jsonify({"error": "No query provided"}), 400
    result = retrieve(user_query)
    return jsonify({"query": user_query, "retrieved_chunk": result})

# -------------------------------
# 5️⃣ Run server
# -------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
