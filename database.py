from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv
import os
import logging

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MONGODB_URL = os.getenv("MONGODB_URL", "mongodb://localhost:27017")
DATABASE_NAME = os.getenv("DATABASE_NAME", "nexus_ai")

class Database:
    client: AsyncIOMotorClient = None
    db = None

db = Database()

async def connect_to_mongo():
    try:
        db.client = AsyncIOMotorClient(MONGODB_URL)
        db.db = db.client[DATABASE_NAME]
        logger.info(f"Connected to MongoDB at {MONGODB_URL}")
        
        # Check existing indexes
        existing_indexes = await db.db["chats"].index_information()
        
        # Create indexes for chats collection
        if "id_1" not in existing_indexes:
            await db.db["chats"].create_index("id", unique=True)
            logger.info("Created index on 'id' field")
        
        if "updated_at_1" not in existing_indexes:
            await db.db["chats"].create_index("updated_at")
            logger.info("Created index on 'updated_at' field")
        
        # Create index for vector collection if it exists
        try:
            await db.db["knowledge_base"].create_index("metadata.category")
            logger.info("Created index on knowledge_base category")
        except:
            pass
            
        logger.info("Database setup completed successfully")
        
    except Exception as e:
        logger.error(f"Error connecting to MongoDB: {str(e)}")
        raise

async def close_mongo_connection():
    if db.client:
        db.client.close()
        logger.info("Disconnected from MongoDB")

def get_database():
    return db.db