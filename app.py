# Import the pipeline function from the transformers library
from transformers import pipeline
import torch

def filter_comments_dynamically(comments, categories):
    """
    Filters a list of comments into custom categories using a zero-shot
    classification model.

    Args:
        comments (list): A list of comment strings to classify.
        categories (list): A list of category labels you want to sort into.

    Returns:
        dict: A dictionary where keys are your categories and values are
              lists of comments that fall into that category.
    """
    print("Loading the AI model... (This might take a moment on the first run)")
    
    # Load a pre-trained zero-shot classification model
    # 'facebook/bart-large-mnli' is a powerful and popular choice for this task.
    # The 'device' argument uses a GPU if available, which is much faster.
    classifier = pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli",
        device=0 if torch.cuda.is_available() else -1
    )
    
    print("Model loaded. Starting classification...")

    # Create a dictionary to hold the filtered comments
    # e.g., {"Question": [], "Feedback": [], ...}
    categorized_comments = {category: [] for category in categories}

    # Analyze each comment one by one
    for comment in comments:
        # The classifier will return scores for each category
        result = classifier(comment, candidate_labels=categories)
        
        # The category with the highest score is our winner
        top_category = result['labels'][0]
        
        # Add the comment to the list for that category
        categorized_comments[top_category].append(comment)
        
        print(f"Comment: '{comment}'  ->  ✅ Classified as: {top_category}")

    return categorized_comments

# --- Let's run a test! ---

# 1. Define a list of sample YouTube comments
sample_comments = [
    "This is amazing! Thanks for the great explanation.",
    "Can you please make a video about black holes next?",
    "Fake news, the government is lying.",
    "I'm a bit confused about the part at 5:32, can someone explain?",
    "first comment!!",
    "Great work, this helped me with my homework!",
    "Your audio is a bit low in this video, might want to check that for next time.",
    "SUBSCRIBE TO MY CHANNEL!!! FREE STUFF HERE"
]

# 2. YOU specify the categories you want to filter into.
# You can change these to anything you want!
custom_categories = [
    "Question", 
    "Feedback or Suggestion", 
    "Appreciation", 
    "Spam or Irrelevant"
]

# 3. Call our function with the comments and your custom categories
filtered_results = filter_comments_dynamically(sample_comments, custom_categories)

# 4. Print the final, organized results
print("\n--- 💡 Final Categorized Comments ---")
for category, comments_list in filtered_results.items():
    print(f"\n## {category} ##")
    if comments_list:
        for c in comments_list:
            print(f"  - {c}")
    else:
        print("  - None")
