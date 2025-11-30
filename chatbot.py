import streamlit as st
import nltk
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

# --- NLTK Setup ---
# Download necessary NLTK data (run once)
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('punkt_tab')

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize

# --- Helper: Create a Dummy File (Optional) ---
# This ensures the code runs even if you don't have a text file yet.
def create_sample_file():
    if not os.path.exists("topic.txt"):
        text = """
        Coffee is a brewed drink prepared from roasted coffee beans, the seeds of berries from certain Coffea species. 
        The history of coffee dates back to the 15th century, and possibly earlier with a number of reports and legends surrounding its first use in the accounts of Ahmed al-Ghaffar in Yemen. 
        The original native population of coffee is thought to have come from East Africa, specifically Ethiopia.
        Coffee plants are now cultivated in over 70 countries, primarily in the equatorial regions of the Americas, Southeast Asia, India, and Africa.
        The two most commonly grown are the highly regarded Arabica, and the less sophisticated but stronger and more hardy Robusta.
        Once ripe, coffee berries are picked, processed, and dried. 
        Dried coffee seeds (referred to as beans) are roasted to varying degrees, depending on the desired flavor.
        Coffee is slightly acidic and can have a stimulating effect on humans because of its caffeine content.
        """
        with open("topic.txt", "w", encoding='utf-8') as f:
            f.write(text.strip())

# --- Core Functions ---

def load_data(file_path):
    """Loads text from a file and splits it into sentences."""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = f.read().replace('\n', ' ')
    # Split text into sentences (this is our "database" of answers)
    sentences = sent_tokenize(data)
    return sentences

def preprocess(text):
    """
    Preprocesses text: Lowercase, remove punctuation, remove stopwords.
    Returns a clean string.
    """
    # 1. Lowercase
    text = text.lower()
    
    # 2. Tokenize
    tokens = word_tokenize(text)
    
    # 3. Remove punctuation and stopwords
    stop_words = set(stopwords.words('english'))
    # You can add custom stopwords here related to your topic if needed
    # stop_words.add("example") 
    
    clean_tokens = [
        word for word in tokens 
        if word not in string.punctuation and word not in stop_words
    ]
    
    # Join back into a string (required for TfidfVectorizer)
    return " ".join(clean_tokens)

def get_most_relevant_sentence(query, sentences):
    """
    Finds the most similar sentence in the text file to the user's query.
    Uses TF-IDF Vectorization and Cosine Similarity.
    """
    # Add the user query to the list of sentences to vectorize them together
    sentences_with_query = sentences + [query]
    
    # Create the Vectorizer
    # We use our custom preprocess function as the preprocessor
    vectorizer = TfidfVectorizer(preprocessor=preprocess)
    
    # Convert sentences to numbers (vectors)
    tfidf_matrix = vectorizer.fit_transform(sentences_with_query)
    
    # Calculate similarity between the user query (last item) and all other sentences
    # tfidf_matrix[-1] is the query, tfidf_matrix[:-1] are the sentences
    cosine_sim = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
    
    # Get the index of the most similar sentence
    # argsort returns indices sorted from low to high, so we take the last one [-1]
    most_similar_index = cosine_sim.argsort()[0][-1]
    
    # Get the actual similarity score
    similarity_score = cosine_sim[0][most_similar_index]
    
    return sentences[most_similar_index], similarity_score

def chatbot(query, sentences):
    """
    Returns a response based on the similarity score.
    """
    relevant_sentence, score = get_most_relevant_sentence(query, sentences)
    
    # Threshold: If the similarity is too low, the bot doesn't know the answer.
    if score < 0.2: # You can adjust this threshold
        return "I'm sorry, I couldn't find relevant information in my text file regarding that."
    else:
        return relevant_sentence

# --- Streamlit App ---

def main():
    # 1. Setup
    st.set_page_config(page_title="Textbook Chatbot", page_icon="🤖")
    
    st.title("🤖 Knowledge Base Chatbot")
    st.write("Ask me a question about the content of your text file!")

    # Check for text file, if not create one
    if not os.path.exists("topic.txt"):
        create_sample_file()
        st.info("No 'topic.txt' found. I created a sample file about Coffee History for you.")

    # 2. Load Data
    try:
        sentences = load_data("topic.txt")
        
        # Sidebar to show the source text (Optional, for debugging)
        with st.sidebar:
            st.header("Source Text")
            st.write(sentences)
    except FileNotFoundError:
        st.error("Error: 'topic.txt' not found. Please add a text file.")
        return

    # 3. User Interface
    user_query = st.text_input("Type your question here:")

    if user_query:
        with st.spinner("Thinking..."):
            response = chatbot(user_query, sentences)
        
        st.success("Response:")
        st.write(response)

if __name__ == "__main__":
    main()