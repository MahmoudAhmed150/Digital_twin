# Digital Twin – Team Mind Shift

## 🔗 Live demo: https://mahmoudahmed150.github.io/Digital_twin/

AI platform that matches young people with intellectual disabilities (starting with Down syndrome)
to jobs that fit them, then keeps the match alive after hiring.

- **Play:** short capability games measure accuracy, speed, focus and instruction following.
- **Scan:** the manager measures the workplace from a phone (noise, light, pace).
- **Match:** Gradient Boosting model with SHAP explanations + an adaptation playbook.
- **Retain:** daily emoji check-ins, Logistic Regression resignation risk and early alerts.

## Two ways to run

**Online (GitHub Pages):** open the live demo link above. The same backend logic and the same
trained models run in the browser (`static/local_backend.js` + `static/models.js`), and demo data
is saved in your browser.

**Full stack (FastAPI):**
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (source .venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
Open http://127.0.0.1:8000 – on localhost the page uses the real FastAPI API.

If you change `ai_engine.py`, run `python export_models.py` to refresh `static/models.js`.

## Files
- `main.py` – FastAPI backend (SQLite)
- `ai_engine.py` – matching model (GBR + SHAP) and retention model (Logistic Regression)
- `index.html` – the web app
- `static/` – browser version of the backend for GitHub Pages
