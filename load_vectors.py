import sys
import os
import pandas as pd
import logging
import numpy as np
from vector_service import vector_service
from dotenv import load_dotenv
from pymongo import MongoClient

# Load environment variables
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_sample_csv_with_numbers():
    """Create a sample CSV file with numerical values for testing"""
    sample_data = {
        'title': [
            'Introduction to Artificial Intelligence',
            'Machine Learning Basics',
            'Python Programming Tips',
            'Natural Language Processing',
            'Vector Databases Explained',
            'FastAPI Best Practices',
            'React Hooks Tutorial',
            'MongoDB Aggregation Pipeline'
        ],
        'category': [
            'AI',
            'Machine Learning',
            'Programming',
            'NLP',
            'Databases',
            'Backend',
            'Frontend',
            'Database'
        ],
        'content': [
            'Artificial Intelligence (AI) is the simulation of human intelligence in machines that are programmed to think and learn.',
            'Machine learning is a subset of AI that enables systems to learn from data and improve from experience.',
            'Python is a versatile programming language. Key features include list comprehensions, decorators, generators, and context managers.',
            'Natural Language Processing (NLP) combines computational linguistics with machine learning to process and analyze large amounts of natural language data.',
            'Vector databases store embeddings for similarity search, enabling semantic search, recommendation systems, and AI applications.',
            'FastAPI is a modern web framework for building APIs with Python. It offers automatic API documentation, data validation, and async support.',
            'React Hooks allow functional components to use state and lifecycle features. Common hooks include useState, useEffect, useContext, and useRef.',
            'MongoDB aggregation pipeline provides data processing and transformation capabilities with stages like $match, $group, $project, and $lookup.'
        ],
        'difficulty_level': [1, 2, 1, 3, 2, 2, 1, 3],
        'rating': [4.5, 4.8, 4.6, 4.9, 4.7, 4.8, 4.9, 4.8],
        'price_usd': [49.99, 59.99, 39.99, 79.99, 69.99, 89.99, 49.99, 99.99],
        'duration_hours': [10, 15, 8, 20, 12, 15, 10, 20],
        'student_count': [15234, 28456, 45678, 12345, 9876, 8765, 34567, 6543]
    }
    
    df = pd.DataFrame(sample_data)
    
    # Create data directory
    os.makedirs('data', exist_ok=True)
    
    csv_path = 'data/knowledge_base.csv'
    df.to_csv(csv_path, index=False)
    logger.info(f"Created sample CSV with numerical values at {csv_path}")
    logger.info(f"Numerical columns: difficulty_level, rating, price_usd, duration_hours, student_count")
    return csv_path

def save_embeddings_to_csv(embeddings_data, csv_path="/home/aisunic3/Pictures/Ai/backend/data/data.csv"):
    """Save only embedding numbers to CSV file"""
    try:
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        
        # Prepare data for CSV - only embeddings
        rows = []
        for idx, emb_data in enumerate(embeddings_data):
            row = {
                'document_id': idx,
                'embedding_vector': emb_data['embedding']  # Save embedding as list/array
            }
            rows.append(row)
        
        # Create DataFrame with embeddings
        df = pd.DataFrame(rows)
        
        # Save to CSV
        df.to_csv(csv_path, index=False)
        logger.info(f"✅ Saved {len(embeddings_data)} embedding vectors to {csv_path}")
        return True
        
    except Exception as e:
        logger.error(f"Error saving embeddings to CSV: {str(e)}")
        return False

def load_csv_to_vector_db(csv_path, clear_existing=True):
    """Load CSV file into vector database and save embeddings to CSV"""
    try:
        # Check if file exists
        if not os.path.exists(csv_path):
            logger.error(f"CSV file not found: {csv_path}")
            return False
        
        # Load CSV with pandas
        df = pd.read_csv(csv_path)
        logger.info(f"Loaded {len(df)} rows from {csv_path}")
        logger.info(f"Columns: {list(df.columns)}")
        
        # Identify numerical columns
        numerical_columns = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        logger.info(f"Numerical columns detected: {numerical_columns}")
        
        # Clear existing data if requested
        if clear_existing:
            mongodb_url = os.getenv("MONGODB_URL", "mongodb://localhost:27017")
            database_name = os.getenv("DATABASE_NAME", "nexus_ai")
            client = MongoClient(mongodb_url)
            db = client[database_name]
            result = db['knowledge_base'].delete_many({})
            logger.info(f"Cleared {result.deleted_count} existing documents")
            client.close()
        
        # Store embeddings to save later
        embeddings_to_save = []
        
        # Process each row using vector_service
        successful = 0
        for idx, row in df.iterrows():
            # Create text representation including all content
            text_parts = []
            metadata = {}
            numerical_values = {}
            
            for col in df.columns:
                value = row[col]
                
                # Handle different data types
                if pd.isna(value):
                    text_parts.append(f"{col}: not available")
                    metadata[col] = None
                elif col in numerical_columns:
                    # Store numerical values separately
                    num_value = float(value) if isinstance(value, float) else int(value)
                    numerical_values[col] = num_value
                    text_parts.append(f"{col}: {value}")
                    metadata[col] = value
                else:
                    text_parts.append(f"{col}: {str(value)}")
                    metadata[col] = str(value)
            
            # Create searchable text
            text_content = " | ".join(text_parts)
            
            # Generate embedding using vector_service
            embedding = vector_service.generate_embedding(text_content)
            
            if embedding:
                # Store embedding for CSV
                embeddings_to_save.append({
                    'document_id': idx,
                    'title': metadata.get('title', f'doc_{idx}'),
                    'embedding': embedding.tolist() if hasattr(embedding, 'tolist') else embedding
                })
                
                # Store document directly using vector_service's db
                document = {
                    'text': text_content,
                    'metadata': metadata,
                    'numerical_values': numerical_values,
                    'embedding': embedding,
                    'source_file': os.path.basename(csv_path)
                }
                
                collection = vector_service.db['knowledge_base']
                collection.insert_one(document)
                successful += 1
            
            if (idx + 1) % 10 == 0:
                logger.info(f"Processed {idx + 1}/{len(df)} rows")
        
        # SAVE ONLY EMBEDDING NUMBERS TO CSV
        if embeddings_to_save:
            embedding_csv_path = "/home/aisunic3/Pictures/Ai/backend/data/data.csv"
            save_embeddings_to_csv(embeddings_to_save, embedding_csv_path)
            logger.info(f"✅ Embedding numbers saved to: {embedding_csv_path}")
        
        logger.info(f"Successfully loaded {successful}/{len(df)} rows into vector database")
        
        # Create indexes for better query performance
        if successful > 0:
            collection = vector_service.db['knowledge_base']
            collection.create_index([("metadata.category", 1)])
            collection.create_index([("source_file", 1)])
            collection.create_index([("numerical_values.rating", 1)])
            collection.create_index([("numerical_values.price_usd", 1)])
            collection.create_index([("numerical_values.difficulty_level", 1)])
            
            logger.info("Created indexes for better query performance")
            
        
        # Display sample of numerical values
        if successful > 0:
            logger.info("\n=== Sample Numerical Values Loaded ===")
            sample = vector_service.db['knowledge_base'].find_one()
            if sample and 'numerical_values' in sample:
                logger.info(f"Numerical values in database: {list(sample['numerical_values'].keys())}")
                logger.info(f"Sample values: {sample['numerical_values']}")

        return True
        
    except Exception as e:
        logger.error(f"Error loading CSV: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_numerical_search():
    """Test numerical search functionality"""
    try:
        logger.info("\n📊 Testing numerical search...")
        
        # Test query for courses with rating > 4.7
        results = vector_service.db['knowledge_base'].find({
            "numerical_values.rating": {"$gte": 4.7}
        })
        
        count = 0
        for doc in results:
            count += 1
            title = doc['metadata'].get('title', 'Unknown')
            rating = doc['numerical_values'].get('rating', 'N/A')
            price = doc['numerical_values'].get('price_usd', 'N/A')
            logger.info(f"  Found: {title} - Rating: {rating}, Price: ${price}")
        
        logger.info(f"✅ Found {count} courses with rating >= 4.7")
        
    except Exception as e:
        logger.error(f"Test failed: {e}")

if __name__ == "__main__":
    # Check if CSV path provided
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
        logger.info(f"Loading CSV from: {csv_path}")
    else:
        logger.info("No CSV path provided. Creating sample CSV with numerical values...")
        csv_path = create_sample_csv_with_numbers()
    
    # Load CSV to vector database
    success = load_csv_to_vector_db(csv_path, clear_existing=True)
    
    if success:
        logger.info("\n✅ Vector database loaded successfully!")
        logger.info(f"✅ Embedding numbers saved to: /home/aisunic3/Pictures/Ai/backend/data/data.csv")
        logger.info("\nYou can now:")
        logger.info("  1. Search the knowledge base using /api/search/knowledge")
        logger.info("  2. Query numerical ranges using /api/search/numerical")
        logger.info("  3. View all documents at /api/knowledge/all")
        logger.info("  4. Check embedding numbers in data.csv file")
        
        # Test numerical search
        test_numerical_search()
    else:
        logger.error("\n❌ Failed to load vector database")