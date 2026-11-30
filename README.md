# **Project Structure**

The project uses a modular architecture where each script has a specific responsibility:

- `cli.py` – Handles user interaction through the command line. Accepts the codebase location and user request, and displays the final result.
- `ticket_handler.py` – Processes and filters the user's request before passing it to the next stage.
- `context_builder.py` – Builds the context required by the AI model using the filtered request and indexed codebase information.
- `ticket_schema.json` – Defines the predefined structure and format of the generated engineering tickets.
- `qwen_client.py` – Handles communication with and execution of the Qwen2.5-Coder-1.5B-Instruct model.
- `validator.py` – Checks whether the generated ticket meets the required structure and criteria.
- `benchmark.py` – Evaluates and benchmarks the model's output.

Each module has a separate responsibility, making the system easier to maintain, test and extend.


# Set up project

In the terminal run:

* pip install -r requirements.txt
* python -m scripts.download_model

now the Qwen-code model is downloaded and the program is runnable
