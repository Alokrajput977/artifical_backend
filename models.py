from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from datetime import datetime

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

class MessageCreate(BaseModel):
    message: Message

class ChatUpdate(BaseModel):
    name: Optional[str] = None
    messages: Optional[List[Message]] = None

# Vector search models
class VectorSearchQuery(BaseModel):
    query: str
    limit: Optional[int] = 5

class VectorSearchResult(BaseModel):
    text: str
    metadata: Dict[str, Any]
    numerical_values: Optional[Dict[str, Any]] = {}  # Added for numerical data
    similarity_score: float
    id: Optional[str] = None  # Added for document identification

# Additional model for numerical range search
class NumericalSearchQuery(BaseModel):
    field: str
    min_value: float
    max_value: float