#!/bin/bash
cd /home/aisunic3/Pictures/Ai/backend
source venv/bin/activate

# Kill any existing process on port 8000
echo "Checking port 8000..."
fuser -k 8000/tcp 2>/dev/null

echo "Starting Nexus AI Server..."
python3 -m uvicorn app:app --reload --host 0.0.0.0 --port 8000
