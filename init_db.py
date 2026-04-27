import os
import sys
import logging
from vector_service import vector_service
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def init_vector_database():
    """Initialize vector database with CSV data on server startup"""
    csv_path = os.path.join(os.path.dirname(__file__), 'data', 'knowledge_base.csv')
    
    if not os.path.exists(csv_path):
        logger.warning(f"CSV file not found at {csv_path}")
        logger.info("Creating sample CSV file...")
        
        # Create sample data if file doesn't exist
        import pandas as pd
        sample_data = {
            'title': ['Introduction to Artificial Intelligence', 'Machine Learning Basics', 'Python Programming Tips'],
            'category': ['AI', 'Machine Learning', 'Programming'],
            'content': ['AI content here', 'ML content here', 'Python content here'],
            'difficulty_level': [1, 2, 1],
            'rating': [4.5, 4.8, 4.6],
            'price_usd': [49.99, 59.99, 39.99],
            'duration_hours': [10, 15, 8],
            'student_count': [15234, 28456, 45678]
        }
        df = pd.DataFrame(sample_data)
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        df.to_csv(csv_path, index=False)
        logger.info(f"Created sample CSV at {csv_path}")
    
    # Check if knowledge_base collection is empty
    collection = vector_service.db['knowledge_base']
    count = collection.count_documents({})
    
    if count == 0:
        logger.info("Loading CSV data into vector database...")
        success = vector_service.load_csv_to_vector_db(csv_path, clear_existing=False)
        if success:
            logger.info(f"✅ Loaded {collection.count_documents({})} documents into vector database")
        else:
            logger.error("❌ Failed to load vector database")
    else:
        logger.info(f"Vector database already has {count} documents. Skipping load.")

if __name__ == "__main__":
    init_vector_database()