
from pathlib import Path

# Model configuration
MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Local model directory
MODEL_DIR = PROJECT_ROOT / "models" / "qwen"

# Ticket Schema 
TICKET_SCHEMA = PROJECT_ROOT / "ticketgen" / "ticket_schema.json"