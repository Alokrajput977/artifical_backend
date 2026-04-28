import aiohttp
import asyncio
import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

class OllamaService:
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self.model = "llama3"  # or "mistral"
        
    async def generate_response(self, prompt: str, system_prompt: str = None) -> Optional[str]:
        """Generate a response from Ollama"""
        try:
            # You can customize the system prompt
            if system_prompt is None:
                system_prompt = "You are Nexus AI, a helpful and friendly AI assistant. Provide clear, informative, and engaging responses."
            
            async with aiohttp.ClientSession() as session:
                payload = {
                    "model": self.model,
                    "prompt": prompt,
                    "system": system_prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "top_k": 40,
                        "num_predict": 500  # Maximum tokens to generate
                    }
                }
                
                async with session.post(
                    f"{self.base_url}/api/generate",
                    json=payload
                ) as response:
                    if response.status == 200:
                        result = await response.json()
                        return result.get("response", "")
                    else:
                        logger.error(f"Ollama API error: {response.status}")
                        return None
                        
        except Exception as e:
            logger.error(f"Error calling Ollama: {str(e)}")
            return None
    
    async def generate_chat_response(self, messages: list) -> Optional[str]:
        """Generate a chat completion response"""
        try:
            # Format messages for Ollama
            formatted_messages = []
            for msg in messages:
                role = msg.get("role")
                content = msg.get("content")
                if role == "user":
                    formatted_messages.append(f"User: {content}")
                elif role == "assistant":
                    formatted_messages.append(f"Assistant: {content}")
            
            # Combine into a conversation string
            conversation = "\n".join(formatted_messages)
            prompt = f"{conversation}\nAssistant: "
            
            async with aiohttp.ClientSession() as session:
                payload = {
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "num_predict": 500
                    }
                }
                
                async with session.post(
                    f"{self.base_url}/api/generate",
                    json=payload
                ) as response:
                    if response.status == 200:
                        result = await response.json()
                        return result.get("response", "")
                    else:
                        logger.error(f"Ollama API error: {response.status}")
                        return None
                        
        except Exception as e:
            logger.error(f"Error calling Ollama: {str(e)}")
            return None

# Singleton instance
ollama_service = OllamaService()