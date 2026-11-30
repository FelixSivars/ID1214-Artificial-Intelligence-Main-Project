
"""This script is used to download the model into the local models folder."""

from huggingface_hub import snapshot_download
from ticketgen import config

if __name__ == "__main__": #This is so that the model only downloads if we run this script directly in the terminal and not at imports
    #This creates a models and directory where the Qwen model is stored
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Here we download the model with the hugging face download function, where repo_id ientifies the Qwen model we want to download
    snapshot_download(
        repo_id=config.MODEL_ID, #The model id can be found in ticketgen/congig.py
        local_dir=config.MODEL_DIR
    )
    
    print(f"Model succesfully saved to {config.MODEL_DIR}")
