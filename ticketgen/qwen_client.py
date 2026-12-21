
# Handles communication with and execution of the Qwen2.5-Coder-1.5B-Instruct model.

# AutoTokenizer converts text into tokens that the model can understand
# AutoModelForCausalLM loads the actual language model.
from transformers import AutoTokenizer, AutoModelForCausalLM
from ticketgen import config

#Needed libraries to enforce constraint output to the JSON ticket format
import json
import torch
from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn

class QwenClient: 

    def __init__(self):

        """
        Initiates a QwenClient object by loading the Qwen tokenizer and language model from the local model directory.
        It also initiates the contraint output following the ticket schema

        This function is used to initialize Qwen before sending prompts and
        generating engineering tickets to the model.
        """

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(config.MODEL_DIR),
            local_files_only=True
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            str(config.MODEL_DIR),
            local_files_only=True,
            dtype="auto"
        ).to("cuda") #Now uses CUDA (aka the GPU) instead of CPU to run LLM which is much faster

        #Print to check if cuda is available and also print the GPU model the program runs on
        print("CUDA available:", torch.cuda.is_available())
        print("Model device:", self.model.device)
        print("Model dtype:", self.model.dtype)

        with open(config.TICKET_SCHEMA, "r", encoding="utf-8") as file:
            #Open and store the ticket json schema
            self.schema = json.load(file)

        self.json_parser = JsonSchemaParser(self.schema)

        self.prefix_allowed_tokens_fn = (
            build_transformers_prefix_allowed_tokens_fn(
                self.tokenizer,
                self.json_parser
            )
        )


    def generate_response(self, prompt):
        """
        Generates a response to the given prompt using the loaded Qwen model.

        Args:
            prompt (str): The input text sent to the model.

        Returns:
            str: The generated response from the model.
        """

        messages = [
            {"role": "user", "content": prompt}
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=1200,
            #Enforcde repetition penalty after noticing that model repeated itself alot in the same response
            repetition_penalty=1.1,
            #constrains the generated tokens according to the ticket schema
            prefix_allowed_tokens_fn=self.prefix_allowed_tokens_fn,
        )

        response = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[-1]:],
            skip_special_tokens=True
        )

        return response




#--------------------------------------------------------------------------------------------
#   HELLO
#   This Function is legacy, do not need it but is still here in code cause maybe i will :))
#   HELLO
#--------------------------------------------------------------------------------------------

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


