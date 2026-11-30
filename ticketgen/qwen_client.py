
# Handles communication with and execution of the Qwen2.5-Coder-1.5B-Instruct model.

# AutoTokenizer converts text into tokens that the model can understand
# AutoModelForCausalLM loads the actual language model.
from transformers import AutoTokenizer, AutoModelForCausalLM
from ticketgen import config

def load_model():
    """
    Loads the Qwen tokenizer and language model from the local model directory.

    This function is used to initialize Qwen before sending prompts and
    generating engineering tickets.

    Returns:
        A tokenizer and a loaded language model:
            tokenizer, model = load_model()
    """

    tokenizer = AutoTokenizer.from_pretrained(
        str(config.MODEL_DIR),
        local_files_only=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        str(config.MODEL_DIR),
        local_files_only=True,
        torch_dtype="auto"
    )

    return tokenizer, model