
from pathlib import Path

# Model configuration
MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Local model directory
MODEL_DIR = PROJECT_ROOT / "models" / "qwen"

# Ticket Schema 
TICKET_SCHEMA = PROJECT_ROOT / "ticketgen" / "ticket_schema.json"

# Enables / Disables LMS
LMS = False
LMS_SERVER_API_HOST = "192.168.1.130:1234"

# LMS Model condigurations
LMS_MODEL = "qwen2.5-coder-1.5b-instruct"
LMS_EMBED = "text-embedding-all-minilm-l6-v2"