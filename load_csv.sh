#!/bin/bash
cd /home/aisunic3/Pictures/Ai/backend
source venv/bin/activate
python3 load_vectors.py
echo "CSV data loaded! You can now start the server with: python3 -m uvicorn app:app --reload"
