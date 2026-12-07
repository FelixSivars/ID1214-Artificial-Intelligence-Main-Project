import argparse
from ticketgen.qwen_client import QwenClient

def main():

# This section is just to test giving prompts by the terminal, can be removed when further UI is developed {
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "prompt",
        type=str,
        help="The request to generate an engineering ticket from"
    )

    args = parser.parse_args()
# }

    #This is where we initialize the Qwen-coder LLM 
    qwen = QwenClient()
    response = qwen.generate_response(args.prompt)
    
    print(response)


if __name__ == "__main__":
    main()