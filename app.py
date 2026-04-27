from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Optional
import logging
import os

from database import connect_to_mongo, close_mongo_connection, get_database
from models import Chat, Message, ChatCreate, MessageCreate, ChatUpdate, VectorSearchQuery, VectorSearchResult
from vector_service import vector_service

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def init_vector_database():
    """Initialize vector database with CSV data on server startup"""
    try:
        csv_path = os.path.join(os.path.dirname(__file__), 'data', 'knowledge_base.csv')
        
        # Check if CSV file exists
        if not os.path.exists(csv_path):
            logger.warning(f"CSV file not found at {csv_path}")
            logger.info("Creating sample CSV file with numerical data...")
            
            # Create sample data if file doesn't exist
            import pandas as pd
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
                    'AI', 'Machine Learning', 'Programming', 'NLP',
                    'Databases', 'Backend', 'Frontend', 'Database'
                ],
                'content': [
                    'Artificial Intelligence (AI) is the simulation of human intelligence in machines...',
                    'Machine learning is a subset of AI that enables systems to learn from data...',
                    'Python is a versatile programming language. Key features include list comprehensions...',
                    'Natural Language Processing (NLP) combines computational linguistics with machine learning...',
                    'Vector databases store embeddings for similarity search, enabling semantic search...',
                    'FastAPI is a modern web framework for building APIs with Python...',
                    'React Hooks allow functional components to use state and lifecycle features...',
                    'MongoDB aggregation pipeline provides data processing and transformation capabilities...'
                ],
                'difficulty_level': [1, 2, 1, 3, 2, 2, 1, 3],
                'rating': [4.5, 4.8, 4.6, 4.9, 4.7, 4.8, 4.9, 4.8],
                'price_usd': [49.99, 59.99, 39.99, 79.99, 69.99, 89.99, 49.99, 99.99],
                'duration_hours': [10, 15, 8, 20, 12, 15, 10, 20],
                'student_count': [15234, 28456, 45678, 12345, 9876, 8765, 34567, 6543]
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
            
    except Exception as e:
        logger.error(f"Error initializing vector database: {str(e)}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting up...")
    await connect_to_mongo()
    
    # Initialize vector database with CSV data
    try:
        logger.info("Initializing vector database...")
        init_vector_database()
        logger.info("Vector database initialization complete")
    except Exception as e:
        logger.error(f"Error initializing vector database: {str(e)}")
    
    yield
    # Shutdown
    logger.info("Shutting down...")
    await close_mongo_connection()

app = FastAPI(title="Nexus AI API", lifespan=lifespan)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001", "http://localhost:5173", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Helper function to convert MongoDB document to Chat object
def doc_to_chat(doc) -> Chat:
    return Chat(
        id=doc["id"],
        name=doc["name"],
        messages=[Message(**msg) for msg in doc["messages"]],
        created_at=doc.get("created_at"),
        updated_at=doc.get("updated_at")
    )

@app.get("/")
async def root():
    return {"message": "Nexus AI API is running", "status": "active"}

# ============ CHAT ENDPOINTS ============

@app.get("/api/chats", response_model=List[Chat])
async def get_all_chats():
    try:
        db = get_database()
        chats_cursor = db["chats"].find().sort("updated_at", -1)
        chats = await chats_cursor.to_list(length=None)
        logger.info(f"Retrieved {len(chats)} chats")
        return [doc_to_chat(chat) for chat in chats]
    except Exception as e:
        logger.error(f"Error getting chats: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/chats/{chat_id}", response_model=Chat)
async def get_chat(chat_id: str):
    try:
        db = get_database()
        chat = await db["chats"].find_one({"id": chat_id})
        if not chat:
            raise HTTPException(status_code=404, detail="Chat not found")
        return doc_to_chat(chat)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting chat {chat_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chats", response_model=Chat, status_code=status.HTTP_201_CREATED)
async def create_chat(chat: ChatCreate):
    try:
        db = get_database()
        
        existing = await db["chats"].find_one({"id": chat.id})
        if existing:
            logger.warning(f"Chat {chat.id} already exists")
            raise HTTPException(status_code=400, detail="Chat already exists")
        
        chat_data = chat.dict()
        current_time = datetime.now().isoformat()
        chat_data["created_at"] = current_time
        chat_data["updated_at"] = current_time
        
        await db["chats"].insert_one(chat_data)
        logger.info(f"Created new chat: {chat.id} - {chat.name}")
        
        created_chat = await db["chats"].find_one({"id": chat.id})
        return doc_to_chat(created_chat)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error creating chat: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.put("/api/chats/{chat_id}", response_model=Chat)
async def update_chat(chat_id: str, chat_update: ChatUpdate):
    try:
        db = get_database()
        
        existing = await db["chats"].find_one({"id": chat_id})
        if not existing:
            raise HTTPException(status_code=404, detail="Chat not found")
        
        update_data = {"updated_at": datetime.now().isoformat()}
        
        if chat_update.name is not None:
            update_data["name"] = chat_update.name
            logger.info(f"Updating chat name: {chat_id} -> {chat_update.name}")
        
        if chat_update.messages is not None:
            update_data["messages"] = [msg.dict() for msg in chat_update.messages]
            logger.info(f"Updating messages for chat: {chat_id}")
        
        await db["chats"].update_one(
            {"id": chat_id},
            {"$set": update_data}
        )
        
        updated_chat = await db["chats"].find_one({"id": chat_id})
        return doc_to_chat(updated_chat)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating chat {chat_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chats/{chat_id}/messages", response_model=Chat)
async def add_message(chat_id: str, message_create: MessageCreate):
    try:
        db = get_database()
        
        existing = await db["chats"].find_one({"id": chat_id})
        if not existing:
            raise HTTPException(status_code=404, detail="Chat not found")
        
        new_message = message_create.message.dict()
        
        await db["chats"].update_one(
            {"id": chat_id},
            {
                "$push": {"messages": new_message},
                "$set": {"updated_at": datetime.now().isoformat()}
            }
        )
        
        if len(existing["messages"]) == 1 and message_create.message.role == "user":
            new_name = message_create.message.content[:30] + ("..." if len(message_create.message.content) > 30 else "")
            await db["chats"].update_one(
                {"id": chat_id},
                {"$set": {"name": new_name}}
            )
            logger.info(f"Updated chat name to: {new_name}")
        
        updated_chat = await db["chats"].find_one({"id": chat_id})
        return doc_to_chat(updated_chat)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error adding message to chat {chat_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/chats/{chat_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_chat(chat_id: str):
    try:
        db = get_database()
        result = await db["chats"].delete_one({"id": chat_id})
        
        if result.deleted_count == 0:
            logger.warning(f"Chat {chat_id} not found for deletion")
            raise HTTPException(status_code=404, detail="Chat not found")
        
        logger.info(f"Deleted chat: {chat_id}")
        return None
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting chat {chat_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ============ VECTOR SEARCH ENDPOINTS ============

@app.post("/api/search/knowledge", response_model=List[VectorSearchResult])
async def search_knowledge(search_query: VectorSearchQuery):
    """Search the knowledge base using vector similarity"""
    try:
        results = vector_service.search_similar(search_query.query, search_query.limit)
        return results
    except Exception as e:
        logger.error(f"Error searching knowledge base: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/search/numerical")
async def search_numerical(field: str, min_value: float, max_value: float):
    """Search documents by numerical value range"""
    try:
        results = vector_service.search_by_numerical_range(field, min_value, max_value)
        return results
    except Exception as e:
        logger.error(f"Error in numerical search: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/knowledge/all")
async def get_all_knowledge():
    """Get all documents from knowledge base"""
    try:
        documents = vector_service.get_all_documents()
        return {
            "total": len(documents),
            "documents": documents
        }
    except Exception as e:
        logger.error(f"Error getting documents: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/knowledge/{document_id}")
async def delete_knowledge_document(document_id: str):
    """Delete a document from knowledge base"""
    try:
        success = vector_service.delete_document(document_id)
        if success:
            return {"message": "Document deleted successfully"}
        else:
            raise HTTPException(status_code=404, detail="Document not found")
    except Exception as e:
        logger.error(f"Error deleting document: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/knowledge/stats")
async def get_knowledge_stats():
    """Get statistics about the knowledge base"""
    try:
        documents = vector_service.get_all_documents()
        
        # Collect numerical fields
        numerical_fields = set()
        for doc in documents:
            numerical_fields.update(doc.get('numerical_values', {}).keys())
        
        return {
            "total_documents": len(documents),
            "status": "active",
            "model": "all-MiniLM-L6-v2",
            "numerical_fields": list(numerical_fields)
        }
    except Exception as e:
        logger.error(f"Error getting stats: {str(e)}")
        return {"total_documents": 0, "status": "error", "error": str(e)}

@app.post("/api/knowledge/reload")
async def reload_knowledge_base():
    """Reload knowledge base from CSV file"""
    try:
        csv_path = os.path.join(os.path.dirname(__file__), 'data', 'knowledge_base.csv')
        success = vector_service.load_csv_to_vector_db(csv_path, clear_existing=True)
        
        if success:
            return {
                "status": "success",
                "message": "Knowledge base reloaded successfully",
                "total_documents": vector_service.db['knowledge_base'].count_documents({})
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to reload knowledge base")
    except Exception as e:
        logger.error(f"Error reloading knowledge base: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/health")
async def health_check():
    try:
        db = get_database()
        await db.command("ping")
        
        # Check vector database status
        vector_count = vector_service.db['knowledge_base'].count_documents({})
        
        return {
            "status": "healthy",
            "database": "connected",
            "vector_search": "available",
            "vector_documents": vector_count
        }
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "database": "disconnected", "error": str(e)}
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)