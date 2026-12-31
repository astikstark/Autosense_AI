# Contributing to AUTOSENSE AI

Thank you for helping improve AUTOSENSE AI!

## Local Setup

1. Fork the repository and create a feature branch:
   ```bash
   git checkout -b feat/your-feature
   ```
2. Create a virtual environment and install backend dependencies plus test tools:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # macOS/Linux: source .venv/bin/activate
   pip install -r backend/requirements.txt httpx pytest
   ```
3. Run the FastAPI server and dashboard locally:
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```
   Open `http://127.0.0.1:8000/dashboard/`.

## Running Tests

Run the test suite before opening a pull request:

```bash
pytest -v
```

You can also run it with Python's standard library test runner:

```bash
python -m unittest discover -s tests -v
```

## Drive-Log CSV Format

Custom drive logs must include these 7 numeric columns:
`engine_temp`, `engine_rpm`, `battery_voltage`, `engine_vibration`, `oil_pressure`, `coolant_temp`, `vehicle_speed`.

## Pull Request Guidelines

- Keep changes focused and include tests for new simulator, ML, or API behavior.
- Never commit `.env*` files (except `.env.example`), `*.db` files, or `__pycache__/` artifacts.
- Preserve the synthetic-model disclaimer across API responses and documentation.
