from sentence_transformers import SentenceTransformer
from pymongo import MongoClient
import logging
import numpy as np
from typing import List, Dict, Any
import os
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorService:
    def __init__(self):
        self.model = None
        self.client = None
        self.db = None
        self.initialize()
    
    def initialize(self):
        """Initialize the embedding model and MongoDB connection"""
        try:
            # Load sentence transformer model
            logger.info("Loading embedding model...")
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("Embedding model loaded successfully")
            
            # Connect to MongoDB
            mongodb_url = os.getenv("MONGODB_URL", "mongodb://localhost:27017")
            self.client = MongoClient(mongodb_url)
            self.db = self.client[os.getenv("DATABASE_NAME", "nexus_ai")]
            logger.info("Connected to MongoDB for vector search")
            
            # Create collection if it doesn't exist
            if 'knowledge_base' not in self.db.list_collection_names():
                self.db.create_collection('knowledge_base')
                logger.info("Created knowledge_base collection")
            
        except Exception as e:
            logger.error(f"Error initializing vector service: {str(e)}")
            raise
    
    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a text string"""
        try:
            embedding = self.model.encode(text)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"Error generating embedding: {str(e)}")
            return []
    
    def load_csv_to_vector_db(self, csv_path: str, clear_existing: bool = True):
        """Load CSV file into vector database with proper numerical value handling"""
        try:
            # Check if file exists
            if not os.path.exists(csv_path):
                logger.error(f"CSV file not found: {csv_path}")
                return False
            
            # Load CSV with pandas
            df = pd.read_csv(csv_path)
            logger.info(f"Loaded {len(df)} rows from {csv_path}")
            logger.info(f"Columns: {list(df.columns)}")
            
            # Clear existing data if requested
            if clear_existing:
                collection = self.db['knowledge_base']
                result = collection.delete_many({})
                logger.info(f"Cleared {result.deleted_count} existing documents")
            
            # Process each row
            successful = 0
            for idx, row in df.iterrows():
                # Create text representation including numerical values
                text_parts = []
                metadata = {}
                
                for col in df.columns:
                    value = row[col]
                    
                    # Handle different data types
                    if pd.isna(value):
                        text_parts.append(f"{col}: not available")
                        metadata[col] = None
                    elif isinstance(value, (int, float)):
                        # Convert numerical values to string for text search
                        text_parts.append(f"{col}: {value}")
                        metadata[col] = float(value) if isinstance(value, float) else int(value)
                    else:
                        text_parts.append(f"{col}: {str(value)}")
                        metadata[col] = str(value)
                
                # Create searchable text
                text_content = " | ".join(text_parts)
                
                # Generate embedding
                embedding = self.generate_embedding(text_content)
                
                if embedding:
                    # Store document with both text and numerical metadata
                    document = {
                        'text': text_content,
                        'metadata': metadata,
                        'embedding': embedding,
                        'numerical_values': {k: v for k, v in metadata.items() if isinstance(v, (int, float))},
                        'source_file': os.path.basename(csv_path)
                    }
                    
                    collection = self.db['knowledge_base']
                    collection.insert_one(document)
                    successful += 1
                
                if (idx + 1) % 10 == 0:
                    logger.info(f"Processed {idx + 1}/{len(df)} rows")
            
            logger.info(f"Successfully loaded {successful}/{len(df)} rows into vector database")
            
            # Create indexes for better query performance
            collection = self.db['knowledge_base']
            collection.create_index([("metadata.category", 1)])
            collection.create_index([("source_file", 1)])
            
            return True
            
        except Exception as e:
            logger.error(f"Error loading CSV: {str(e)}")
            return False
    
    def search_similar(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Search for similar documents using cosine similarity"""
        try:
            # Generate query embedding
            query_embedding = self.generate_embedding(query)
            
            if not query_embedding:
                return []
            
            # Get all documents from knowledge base
            collection = self.db['knowledge_base']
            documents = list(collection.find({}))
            
            if not documents:
                logger.warning("No documents found in knowledge_base collection")
                return []
            
            # Calculate cosine similarity for each document
            results = []
            for doc in documents:
                doc_embedding = doc.get('embedding', [])
                if doc_embedding:
                    # Calculate cosine similarity
                    similarity = self.cosine_similarity(query_embedding, doc_embedding)
                    
                    # Include numerical values in results
                    result_item = {
                        'text': doc.get('text', ''),
                        'metadata': doc.get('metadata', {}),
                        'numerical_values': doc.get('numerical_values', {}),
                        'similarity_score': float(similarity),
                        'id': str(doc.get('_id', ''))
                    }
                    results.append(result_item)
            
            # Sort by similarity score (descending) and return top results
            results.sort(key=lambda x: x['similarity_score'], reverse=True)
            return results[:limit]
            
        except Exception as e:
            logger.error(f"Error searching similar documents: {str(e)}")
            return []
    
    def search_by_numerical_range(self, field: str, min_value: float, max_value: float) -> List[Dict[str, Any]]:
        """Search documents by numerical value range"""
        try:
            collection = self.db['knowledge_base']
            query = {
                f"numerical_values.{field}": {
                    "$gte": min_value,
                    "$lte": max_value
                }
            }
            
            results = list(collection.find(query))
            
            # Format results
            formatted_results = []
            for doc in results:
                formatted_results.append({
                    'text': doc.get('text', ''),
                    'metadata': doc.get('metadata', {}),
                    'numerical_values': doc.get('numerical_values', {}),
                    'id': str(doc.get('_id', ''))
                })
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error searching by numerical range: {str(e)}")
            return []
    
    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        try:
            vec1 = np.array(vec1)
            vec2 = np.array(vec2)
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            return float(dot_product / (norm1 * norm2))
        except Exception as e:
            logger.error(f"Error calculating cosine similarity: {str(e)}")
            return 0.0
    
    def get_knowledge_context(self, query: str, limit: int = 3) -> str:
        """Get relevant knowledge context for a query"""
        results = self.search_similar(query, limit)
        
        if not results:
            return ""
        
        context_parts = []
        for result in results:
            if result['similarity_score'] > 0.3:
                context_parts.append(f"• {result['text']}")
        
        if context_parts:
            return "Relevant information from knowledge base:\n" + "\n".join(context_parts)
        
        return ""
    
    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Get all documents from knowledge base"""
        try:
            collection = self.db['knowledge_base']
            documents = list(collection.find({}, {'embedding': 0}))  # Exclude embedding for performance
            return documents
        except Exception as e:
            logger.error(f"Error getting documents: {str(e)}")
            return []
    
    def delete_document(self, document_id: str) -> bool:
        """Delete a document from knowledge base"""
        try:
            from bson.objectid import ObjectId
            collection = self.db['knowledge_base']
            result = collection.delete_one({'_id': ObjectId(document_id)})
            return result.deleted_count > 0
        except Exception as e:
            logger.error(f"Error deleting document: {str(e)}")
            return False

# Singleton instance
vector_service = VectorService()