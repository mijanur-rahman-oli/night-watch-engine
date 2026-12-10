# Night Watch Testing & Deployment Commands (Windows Git Bash)

## 1. Local Setup
```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add GROQ_API_KEY and GEMINI_API_KEY
```

## 2. Run Full Automated Test Suite (Offline + Live API)
```bash
python -m pytest -v
```

## 3. Run Local Server
```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 4. Test Live Deployed Render URL (Replace URL below)
```bash
LIVE_BASE_URL="https://YOUR-SERVICE.onrender.com" python -m pytest tests/test_live_deploy.py -v
```
