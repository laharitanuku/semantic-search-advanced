"""
download_data.py  ──  Run this ONCE before anything else.
Downloads ~1,000 Wikipedia articles and saves to data/documents.csv
"""

import pandas as pd
import os
import wikipedia

os.makedirs("data", exist_ok=True)

print("⏳ Downloading Wikipedia articles (this takes ~1-2 minutes)...")

# List of interesting topics to fetch Wikipedia articles for
topics = [
    "Machine Learning", "Artificial Intelligence", "Deep Learning", "Neural Network",
    "Python (programming language)", "Computer Science", "Data Science", "Big Data",
    "Quantum Computing", "Blockchain", "Internet", "World Wide Web",
    "Operating System", "Database", "Algorithm", "Software Engineering",
    "Computer Vision", "Natural Language Processing", "Robotics", "Cloud Computing",
    "Linux", "Windows", "macOS", "Mobile Computing", "Internet of Things",
    "Cybersecurity", "Cryptography", "Computer Network", "Virtual Reality",
    "Augmented Reality", "Game Development", "Web Development", "API",
    "Microservices", "Docker", "Kubernetes", "DevOps", "Continuous Integration",
    "Agile Software Development", "Object-oriented Programming", "Functional Programming",
    "Concurrency (computer science)", "Distributed Computing", "GPU", "CUDA",
    "TensorFlow", "PyTorch", "Keras", "Scikit-learn", "Pandas (software)",
    "NumPy", "SciPy", "Jupyter (software)", "Data Mining", "Information Retrieval"
]

articles = []
failed = []

for i, topic in enumerate(topics, 1):
    if len(articles) >= 1000:
        break
    try:
        print(f"  [{i}/{len(topics)}] Fetching: {topic}...", end="", flush=True)
        page = wikipedia.page(topic, auto_suggest=False)
        articles.append({
            "title": page.title,
            "text": page.content
        })
        print(" ✓")
    except wikipedia.exceptions.DisambiguationError:
        print(" (skipped: disambiguation)")
        failed.append(topic)
    except wikipedia.exceptions.PageError:
        print(" (skipped: not found)")
        failed.append(topic)
    except Exception as e:
        print(f" (skipped: {type(e).__name__})")
        failed.append(topic)

# Convert to DataFrame
df = pd.DataFrame(articles)

# Remove very short articles (stubs)
df = df[df["text"].str.len() > 200].reset_index(drop=True)

df.to_csv("data/documents.csv", index=False)
print(f"✅ Saved {len(df)} articles → data/documents.csv")
print(df[["title"]].head(10))
