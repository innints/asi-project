import json
import os
import sqlite3
import urllib.request

BASE_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("API_KEY", "dev-secret-key")
DB_PATH = os.getenv("SQLITE_DB_PATH", "/app/data/predictions.db")

SAMPLE_PAYLOAD = {
    "Call Failure": 8,
    "Complains": 0,
    "Subscription Length": 38,
    "Charge Amount": 0,
    "Seconds of Use": 4370,
    "Frequency of use": 71,
    "Frequency of SMS": 5,
    "Distinct Called Numbers": 17,
    "Age Group": 3,
    "Tariff Plan": 1,
    "Status": 1,
    "Age": 30,
}


def main() -> None:
    with urllib.request.urlopen(f"{BASE_URL}/healthz", timeout=10) as resp:
        assert resp.status == 200, f"/healthz returned {resp.status}"
        health = json.loads(resp.read().decode("utf-8"))
    print("1. /healthz OK:", health)

    persistence = health.get("persistence") or health.get("persistence_mode")
    assert persistence in {"sql", "disabled"}, f"Unknown persistence mode: {persistence}"
    print("2. persistence mode:", persistence)

    data = json.dumps(SAMPLE_PAYLOAD).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/predict",
        data=data,
        headers={"Content-Type": "application/json", "X-API-Key": API_KEY},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        assert resp.status == 200, f"/predict returned {resp.status}"
        pred = json.loads(resp.read().decode("utf-8"))
    print("3. /predict OK:", pred)

    for field in ("label", "positive_probability", "model_version"):
        assert field in pred, f"Missing field {field} in {pred}"
    print("4. Schema OK")

    if persistence == "sql":
        con = sqlite3.connect(DB_PATH)
        cur = con.cursor()
        count = cur.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        con.close()
        assert count >= 1, "No records in predictions table"
        print(f"5. SQLite OK (records: {count})")
    else:
        print("5. persistence=disabled OK")


if __name__ == "__main__":
    main()
