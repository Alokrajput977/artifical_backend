from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel
import logging
import aiohttp
import asyncio
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============ MODELS ============

class Message(BaseModel):
    id: str
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: str

class Chat(BaseModel):
    id: str
    name: str
    messages: List[Message]
    created_at: Optional[str] = None
    updated_at: Optional[str] = None

class ChatCreate(BaseModel):
    id: str
    name: str
    messages: List[Message]

class AIMessageRequest(BaseModel):
    message: str

class AIMessageResponse(BaseModel):
    ai_response: str
    chat: Chat

# ============ DATABASE (In-memory fallback) ============

# In-memory storage
memory_chats = {}

# Try to import MongoDB, but don't fail if not available
try:
    from motor.motor_asyncio import AsyncIOMotorClient
    MONGODB_AVAILABLE = True
    logger.info("MongoDB driver loaded successfully")
except ImportError:
    MONGODB_AVAILABLE = False
    logger.warning("Motor not installed. Using in-memory storage only.")

# MongoDB connection
mongo_client = None
db = None

async def connect_to_mongo():
    global mongo_client, db
    if MONGODB_AVAILABLE:
        try:
            mongodb_url = os.getenv("MONGODB_URL", "mongodb://localhost:27017")
            database_name = os.getenv("DATABASE_NAME", "nexus_ai")
            mongo_client = AsyncIOMotorClient(mongodb_url)
            db = mongo_client[database_name]
            # Test connection
            await db.command("ping")
            logger.info(f"✅ Connected to MongoDB at {mongodb_url}")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            logger.info("Falling back to in-memory storage")
            return False
    return False

async def close_mongo_connection():
    global mongo_client
    if mongo_client:
        mongo_client.close()
        logger.info("Closed MongoDB connection")

# ============ OLLAMA SERVICE ============

class OllamaService:
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self.model = "llama3.2"  # or "llama3", "mistral"
        self.available = False
        
    async def test_connection(self):
        """Test if Ollama is running and model is available"""
        try:
            async with aiohttp.ClientSession() as session:
                # Check if Ollama is running
                async with session.get(f"{self.base_url}/api/tags") as response:
                    if response.status == 200:
                        result = await response.json()
                        models = result.get("models", [])
                        model_names = [m.get("name", "") for m in models]
                        
                        # Check if our model exists
                        model_exists = any(self.model in name for name in model_names)
                        if not model_exists:
                            logger.warning(f"⚠️ Model '{self.model}' not found. Available: {model_names}")
                            logger.info(f"Please run: ollama pull {self.model}")
                        else:
                            self.available = True
                            logger.info(f"✅ Ollama connected. Model '{self.model}' available.")
                        return True
                    else:
                        logger.error(f"❌ Ollama not responding at {self.base_url}")
                        return False
        except Exception as e:
            logger.error(f"❌ Ollama connection error: {e}")
            return False
    
    async def generate_response(self, user_message: str, conversation_history: List[dict] = None) -> Optional[str]:
        """Generate a response from Ollama"""
        if not self.available:
            # Fallback response when Ollama is not available
            return self.get_fallback_response(user_message)
        
        try:
            # Build system prompt
            system_prompt = """You are Nexus AI, a powerful and helpful AI assistant. You are friendly, knowledgeable, and engaging.
Provide clear, detailed, and accurate responses. Be conversational but informative.
If you don't know something, say so honestly. Use emojis occasionally to make responses more engaging.
Keep responses concise but thorough. Always be helpful and respectful."""

            # Build conversation context
            messages = [{"role": "system", "content": system_prompt}]
            
            if conversation_history:
                # Add last 10 messages for context
                for msg in conversation_history[-10:]:
                    messages.append(msg)
            
            messages.append({"role": "user", "content": user_message})
            
            async with aiohttp.ClientSession() as session:
                payload = {
                    "model": self.model,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "top_k": 40,
                        "num_predict": 1000,
                        "repeat_penalty": 1.1
                    }
                }
                
                async with session.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=60)
                ) as response:
                    if response.status == 200:
                        result = await response.json()
                        ai_response = result.get("message", {}).get("content", "")
                        if ai_response:
                            logger.info(f"✅ Ollama generated response: {ai_response[:100]}...")
                            return ai_response
                        else:
                            logger.error("Empty response from Ollama")
                            return self.get_fallback_response(user_message)
                    else:
                        error_text = await response.text()
                        logger.error(f"Ollama API error {response.status}: {error_text}")
                        return self.get_fallback_response(user_message)
                        
        except asyncio.TimeoutError:
            logger.error("Ollama request timeout")
            return "⏰ The AI response is taking too long. Please try again in a moment."
        except Exception as e:
            logger.error(f"Error calling Ollama: {str(e)}")
            return self.get_fallback_response(user_message)
    
    def get_fallback_response(self, user_message: str) -> str:
        """Fallback when Ollama is not available"""
        import random
        responses = [
            f"🤖 I received your message: '{user_message[:100]}...' However, the AI service is currently unavailable. Please make sure Ollama is installed and running.\n\nTo fix this:\n1. Run `ollama serve` in a terminal\n2. Run `ollama pull llama3.2`\n3. Restart this server",
            
            f"💡 I'd love to help with that! But I need Ollama to be running. Please start Ollama with `ollama serve` in your terminal, then pull the model with `ollama pull llama3.2`",
            
            f"🔧 **Ollama Not Detected**\n\nTo enable AI responses:\n1. Install Ollama from https://ollama.ai\n2. Run `ollama pull llama3.2`\n3. Run `ollama serve`\n\nYour message was: '{user_message[:100]}...'"
        ]
        return random.choice(responses)

# Create global Ollama service instance
ollama_service = OllamaService()

# ============ STORAGE FUNCTIONS ============

async def save_chat(chat: Chat):
    """Save chat to storage (MongoDB or in-memory)"""
    chat_data = chat.dict()
    current_time = datetime.now().isoformat()
    if not chat_data.get("created_at"):
        chat_data["created_at"] = current_time
    chat_data["updated_at"] = current_time
    
    if db is not None:
        try:
            await db["chats"].update_one(
                {"id": chat.id},
                {"$set": chat_data},
                upsert=True
            )
            logger.info(f"💾 Chat saved to MongoDB: {chat.id}")
            return
        except Exception as e:
            logger.error(f"MongoDB save error: {e}")
    
    # Fallback to in-memory
    memory_chats[chat.id] = chat_data
    logger.info(f"💾 Chat saved to memory: {chat.id}")

async def get_all_chats():
    """Get all chats from storage"""
    if db is not None:
        try:
            cursor = db["chats"].find().sort("updated_at", -1)
            chats = await cursor.to_list(length=None)
            return [Chat(**chat) for chat in chats]
        except Exception as e:
            logger.error(f"MongoDB read error: {e}")
    
    # Fallback to in-memory
    chats = list(memory_chats.values())
    chats.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    return [Chat(**chat) for chat in chats]

async def get_chat(chat_id: str):
    """Get single chat by ID"""
    if db is not None:
        try:
            chat = await db["chats"].find_one({"id": chat_id})
            if chat:
                return Chat(**chat)
        except Exception as e:
            logger.error(f"MongoDB read error: {e}")
    
    # Fallback to in-memory
    if chat_id in memory_chats:
        return Chat(**memory_chats[chat_id])
    return None

async def delete_chat(chat_id: str):
    """Delete chat from storage"""
    if db is not None:
        try:
            await db["chats"].delete_one({"id": chat_id})
            logger.info(f"🗑️ Chat deleted from MongoDB: {chat_id}")
        except Exception as e:
            logger.error(f"MongoDB delete error: {e}")
    
    # Fallback to in-memory
    if chat_id in memory_chats:
        del memory_chats[chat_id]
        logger.info(f"🗑️ Chat deleted from memory: {chat_id}")

# ============ FASTAPI APP ============

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("\n" + "="*60)
    print("🚀 NEXUS AI API SERVER STARTING")
    print("="*60)
    logger.info("Starting Nexus AI API...")
    await connect_to_mongo()
    await ollama_service.test_connection()
    yield
    # Shutdown
    print("\n" + "="*60)
    print("👋 NEXUS AI API SERVER SHUTTING DOWN")
    print("="*60)
    await close_mongo_connection()

app = FastAPI(title="Nexus AI API", lifespan=lifespan)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============ API ENDPOINTS ============

@app.get("/")
async def root():
    return {
        "message": "Nexus AI API is running",
        "status": "active",
        "ollama_available": ollama_service.available,
        "model": ollama_service.model,
        "storage": "MongoDB" if db else "In-Memory"
    }

@app.get("/api/chats")
async def get_all_chats_endpoint():
    """Get all chats"""
    try:
        chats = await get_all_chats()
        logger.info(f"Retrieved {len(chats)} chats")
        return chats
    except Exception as e:
        logger.error(f"Error getting chats: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/chats/{chat_id}")
async def get_chat_endpoint(chat_id: str):
    """Get single chat by ID"""
    try:
        chat = await get_chat(chat_id)
        if not chat:
            raise HTTPException(status_code=404, detail="Chat not found")
        return chat
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting chat {chat_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chats", status_code=status.HTTP_201_CREATED)
async def create_chat_endpoint(chat: ChatCreate):
    """Create new chat"""
    try:
        existing = await get_chat(chat.id)
        if existing:
            raise HTTPException(status_code=400, detail="Chat already exists")
        
        chat_data = Chat(
            id=chat.id,
            name=chat.name,
            messages=chat.messages,
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat()
        )
        await save_chat(chat_data)
        logger.info(f"✅ Created new chat: {chat.id}")
        return chat_data
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error creating chat: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chats/{chat_id}/messages")
async def add_message_endpoint(chat_id: str, message: dict):
    """Add a message to chat"""
    try:
        chat = await get_chat(chat_id)
        if not chat:
            raise HTTPException(status_code=404, detail="Chat not found")
        
        # Create message object
        new_message = Message(
            id=message.get("id", f"msg_{datetime.now().timestamp()}"),
            role=message.get("role", "user"),
            content=message.get("content", ""),
            timestamp=datetime.now().isoformat()
        )
        
        # Add the message
        chat.messages.append(new_message)
        chat.updated_at = datetime.now().isoformat()
        
        # Update chat name if it's the first user message
        user_messages = [m for m in chat.messages if m.role == "user"]
        if len(user_messages) == 1 and new_message.role == "user":
            new_name = new_message.content[:30] + ("..." if len(new_message.content) > 30 else "")
            chat.name = new_name
        
        await save_chat(chat)
        logger.info(f"✅ Added message to chat {chat_id}")
        return chat
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error adding message: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/chats/{chat_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_chat_endpoint(chat_id: str):
    """Delete a chat"""
    try:
        await delete_chat(chat_id)
        return None
    except Exception as e:
        logger.error(f"Error deleting chat {chat_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ============ MAIN AI ENDPOINT - OLLAMA INTEGRATION ============

@app.post("/api/chats/{chat_id}/ai-message", response_model=AIMessageResponse)
async def get_ai_response(chat_id: str, request: AIMessageRequest):
    """
    Get AI response from Ollama based on user message
    This is the main endpoint that integrates with Ollama
    """
    try:
        logger.info(f"📨 Received message for chat {chat_id}: {request.message[:100]}...")
        
        # Get the chat
        chat = await get_chat(chat_id)
        if not chat:
            raise HTTPException(status_code=404, detail="Chat not found")
        
        user_message = request.message
        
        # Add user message to chat
        user_msg = Message(
            id=f"user_{int(datetime.now().timestamp() * 1000)}",
            role="user",
            content=user_message,
            timestamp=datetime.now().isoformat()
        )
        chat.messages.append(user_msg)
        
        # Save user message immediately
        await save_chat(chat)
        
        # Prepare conversation history for Ollama
        conversation_history = []
        for msg in chat.messages[:-1]:  # Exclude the new user message
            conversation_history.append({
                "role": msg.role,
                "content": msg.content
            })
        
        # Get AI response from Ollama
        logger.info(f"🤖 Sending to Ollama...")
        ai_response_text = await ollama_service.generate_response(user_message, conversation_history)
        
        if not ai_response_text:
            ai_response_text = "I'm having trouble connecting to my AI engine. Please check if Ollama is running with `ollama serve`"
        
        # Add AI response to chat
        ai_msg = Message(
            id=f"assistant_{int(datetime.now().timestamp() * 1000)}",
            role="assistant",
            content=ai_response_text,
            timestamp=datetime.now().isoformat()
        )
        chat.messages.append(ai_msg)
        chat.updated_at = datetime.now().isoformat()
        
        # Save updated chat with AI response
        await save_chat(chat)
        
        logger.info(f"✅ AI response generated and saved for chat {chat_id}")
        
        return AIMessageResponse(
            ai_response=ai_response_text,
            chat=chat
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error in AI response: {str(e)}")
        raise HTTPException(status_code=500, detail=f"AI service error: {str(e)}")

# ============ HEALTH CHECK ============

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    chat_count = len(memory_chats) if not db else await db["chats"].count_documents({})
    return {
        "status": "healthy",
        "mongodb": db is not None,
        "ollama": ollama_service.available,
        "model": ollama_service.model,
        "chat_count": chat_count,
        "timestamp": datetime.now().isoformat()
    }

# ============ RUN THE APP ============

if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*60)
    print("🚀 NEXUS AI API SERVER")
    print("="*60)
    print(f"📍 Server URL: http://localhost:8000")
    print(f"📚 API Docs: http://localhost:8000/docs")
    print(f"🤖 AI Model: {ollama_service.model}")
    print(f"💾 Storage: MongoDB (if available) or In-Memory")
    print("\n⚠️  IMPORTANT: Make sure Ollama is running!")
    print("   In a separate terminal, run:")
    print("   ┌─────────────────────────────────────┐")
    print("   │  ollama serve                        │")
    print(f"   │  ollama pull {ollama_service.model}  │")
    print("   └─────────────────────────────────────┘")
    print("="*60 + "\n")
    
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8000, 
        reload=False,  # Set to False to avoid import issues
        log_level="info"
    )