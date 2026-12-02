# ThaparVerse

Interactive 3D campus portal and AI student assistant for **Thapar Institute of Engineering and Technology (TIET), Patiala**.

## Features

- **Real 3D Campus (OpenStreetMap + Three.js):** 159 extruded buildings (53 named blocks, hostels, dining hubs, sports fields), 156 roads & internal campus walkways with curbs and road markings, time-of-day lighting (`Dawn`, `Day`, `Dusk`, `Night`), minimap, and guided campus tour.
- **ThaparVerse AI Assistant (`backend/`):**
  - **Professor & Cabin Directory (`POST /faculty`, `data/faculty.json`):** Look up professor/office cabins, floors, blocks, emails, and automatically fly the 3D camera to their building.
  - **Campus Building Search (`POST /search`, `POST /chat`):** Semantic search across all 53 named campus locations (`data/locations.json`) with camera fly-to.
  - **Official TIET Document RAG (`POST /ask`, `POST /assistant`):** Hybrid retrieval (TF-IDF + BM25 + Reciprocal Rank Fusion + Arabic/Roman numeral expansion) across 30 official TIET PDFs (`data/documents/`) and verified FAQs (`data/faqs/faqs.json`), powered by Google Gemini (`GEMINI_API_KEY`) with citation checks and an extractive fallback if no API key is set.

## Project structure

```text
thaparverse/
├── public/
│   └── index.html                  # 3D OSM campus viewer + live AI assistant UI
├── backend/
│   ├── main.py                     # FastAPI API (/assistant, /faculty, /search, /chat, /ask)
│   ├── ingest.py                   # Builds hybrid index from PDFs, FAQs, locations & faculty
│   ├── rag/                        # Extraction, chunking, hybrid retrieval, intent & Gemini answer
│   ├── data/
│   │   ├── documents/              # 30 official TIET PDFs + manifest.json
│   │   ├── faqs/faqs.json          # Verified student FAQs
│   │   ├── locations.json          # 53 named campus buildings synced with public/index.html
│   │   ├── faculty.json            # Professor & office cabin directory
│   │   └── contacts.json           # Department/office escalation directory
│   ├── scripts/import_faculty_csv.py
│   ├── tests/test_backend.py
│   ├── Dockerfile
│   └── requirements.txt
└── .github/workflows/deploy.yml
```

## Run locally

### 1. Start the AI Backend (`http://localhost:8000`)

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env   # optional: add your GEMINI_API_KEY from https://aistudio.google.com
python ingest.py
uvicorn main:app --reload --port 8000
```

### 2. Start the 3D Frontend (`http://localhost:5173`)

```powershell
cd public
python -m http.server 5173
```

Open **http://localhost:5173** and click the orange **Campus assistant** button in the bottom-right corner.

## Adding Professor Cabin Numbers

Edit [backend/data/faculty.json](backend/data/faculty.json) or bulk-import a CSV file:

```powershell
python scripts/import_faculty_csv.py your_faculty.csv
python ingest.py
```

CSV columns: `name,department,building_id,building_name,floor,cabin,email,role,office_hours,specialization,aliases`.

## Deployment

- **Frontend (`public/`):** Deploy to **Netlify** (or AWS S3 + CloudFront).
- **Backend (`backend/`):** Deploy as a Python web service or Docker container on **Render**, **Railway**, **Fly.io**, or **AWS App Runner / EC2** with `ALLOWED_ORIGINS=https://thaparverse.netlify.app` and `GEMINI_API_KEY` set.
- Point the frontend to your deployed backend URL by setting `<meta name="thaparverse-api" content="https://your-backend-url">` in `public/index.html` or clicking the **API** button inside the chatbot header.

## License

MIT
