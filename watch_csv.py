import time
import os
import hashlib
from vector_service import vector_service
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def get_file_hash(filepath):
    """Get MD5 hash of file"""
    hasher = hashlib.md5()
    with open(filepath, 'rb') as f:
        buf = f.read()
        hasher.update(buf)
    return hasher.hexdigest()

def watch_csv_file(csv_path='data/knowledge_base.csv', check_interval=5):
    """Watch CSV file for changes and reload automatically"""
    if not os.path.exists(csv_path):
        logger.error(f"CSV file not found: {csv_path}")
        return
    
    last_hash = get_file_hash(csv_path)
    logger.info(f"Watching CSV file: {csv_path}")
    logger.info(f"Initial hash: {last_hash}")
    
    try:
        while True:
            time.sleep(check_interval)
            current_hash = get_file_hash(csv_path)
            
            if current_hash != last_hash:
                logger.info("CSV file changed! Reloading...")
                success = vector_service.load_csv_to_vector_db(csv_path, clear_existing=True)
                if success:
                    logger.info("✅ Vector database reloaded successfully")
                    last_hash = current_hash
                else:
                    logger.error("❌ Failed to reload vector database")
    except KeyboardInterrupt:
        logger.info("Stopping CSV watcher...")

if __name__ == "__main__":
    watch_csv_file()