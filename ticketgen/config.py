
from pathlib import Path

# Model configuration
MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Local model directory
MODEL_DIR = PROJECT_ROOT / "models" / "qwen2.5-coder-3b-instruct"

# Ticket Schema 
TICKET_SCHEMA = PROJECT_ROOT / "ticketgen" / "ticket_schema.json"