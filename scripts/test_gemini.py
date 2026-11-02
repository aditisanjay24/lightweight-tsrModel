"""
Quick Gemini connectivity check (no YOLO / no invoice pipeline).

Run in the same PowerShell session where GEMINI_API_KEY is set:
  python scripts/test_gemini.py
  python scripts/test_gemini.py --model gemini-3.8-flash
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Test Gemini API connectivity")
    parser.add_argument("--model", default=None, help="Override model id")
    args = parser.parse_args()

    cfg = load_config()
    model = args.model or cfg.get("gemini_fallback", {}).get("model", "gemini-3.5-flash-lite")
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        print("FAIL: GEMINI_API_KEY is not set in this shell.")
        print('  Fix:  $env:GEMINI_API_KEY = "your_key"')
        return 2

    print(f"OK: API key present (len={len(key)})")
    print(f"Testing model: {model}")

    try:
        from google import genai
        from google.genai import types
    except Exception as exc:
        print(f"FAIL: google-genai not installed ({exc})")
        print("  Fix:  pip install -r requirements-enhancements.txt")
        return 3

    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(timeout=20000),
    )

    try:
        resp = client.models.generate_content(
            model=model,
            contents="Reply with exactly one word: OK",
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=16,
            ),
        )
        text = (resp.text or "").strip().replace("\n", " ")
        print(f"OK: Gemini responded -> {text!r}")
        print("Conclusion: auth + model name work. 503 UNAVAILABLE is Google server load, not our pipeline code.")
        return 0
    except Exception as exc:
        msg = str(exc)
        print(f"FAIL: {type(exc).__name__}: {msg[:600]}")
        if "503" in msg or "UNAVAILABLE" in msg:
            print("Conclusion: Google model is busy/overloaded right now (not a bug in our code).")
            print("Try again later, or try --model gemini-3.5-flash-lite / gemini-3.8-flash")
            return 4
        if "404" in msg or "NOT_FOUND" in msg:
            print("Conclusion: model name is wrong/retired for your account.")
            return 5
        if "401" in msg or "403" in msg or "API_KEY" in msg.upper() or "PERMISSION" in msg.upper():
            print("Conclusion: API key invalid or missing permission.")
            return 6
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            print("Conclusion: quota / rate limit hit for this key/model.")
            return 7
        print("Conclusion: unexpected API error — paste this output if you need help.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
