import argparse
from ticketgen.qwen_client import QwenClient

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "prompt",
        type=str,
        help="The request to generate an engineering ticket from"
    )

    args = parser.parse_args()

    qwen = QwenClient()
    response = qwen.generate_response(args.prompt)
    
    print(response)


if __name__ == "__main__":
    main()