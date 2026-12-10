from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

# Step 1: Load the multilingual model
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# Step 2: Write sentences with similar meanings
sentences = [
    "I am happy today.",
    "मैं आज खुश हूँ।",
    "मी आज आनंदी आहे.",
    "The weather is very hot.",
    "आज मुझे बहुत भूख लगी है।",
    "मला क्रिकेट खेळायला आवडते."
]

# Step 3: Convert sentences into embeddings
embeddings = model.encode(sentences)

# Step 4: Calculate similarity between every pair
similarity_matrix = cosine_similarity(embeddings)

# Step 5: Display the results
results = pd.DataFrame(
    similarity_matrix,
    index=sentences,
    columns=sentences
)
print("\nCosine Similarity Results:\n")

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        print(
            f"Sentence 1: {sentences[i]}\n"
            f"Sentence 2: {sentences[j]}\n"
            f"Similarity Score: {similarity_matrix[i][j]:.3f}\n"
            f"{'-' * 50}"
        )