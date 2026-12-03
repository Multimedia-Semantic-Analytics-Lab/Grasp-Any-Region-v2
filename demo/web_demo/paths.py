"""Resolve demo resources independently of the shell working directory."""
from pathlib import Path

WEB_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_ROOT.parents[1]
ASSETS_DIR = WEB_ROOT / "assets"
FRONTEND_DIR = WEB_ROOT / "frontend"
RUNTIME_DIR = WEB_ROOT / "runtime"
