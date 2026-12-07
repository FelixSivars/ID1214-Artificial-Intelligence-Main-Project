import argparse
from ticketgen.qwen_client import QwenClient


import argparse
import pathlib
import sys
from ticket_handler import filter_codebase_files

def parse_args():
    parser = argparse.ArgumentParser(
                description='AI-supported ticket generation system that reads a natural language request' 
                + '\nand analyses a codebase to produce a structured engineering ticket.',
                epilog='Example: \ncli.py -r "Python function that calculates the sum of two numbers"',
                formatter_class=argparse.RawDescriptionHelpFormatter,
            )

    parser.add_argument(
        "-f",
        "--filepath",
        type=pathlib.Path,
        default=pathlib.Path("."),
        help="Path to the target codebase directory (default: current directory).",
    )
    parser.add_argument(
        "-r",
        "--request",
        help="Your request or task for the codebase.",
    )

    return parser.parse_args()

def validate_args(args):
    if (args.request == None):
        args.filepath = pathlib.Path(input("Path to the target codebase directory (default: current directory):\n"))
        args.request = input("Enter your request:\n")

        if(args.filepath == ''):
            args.filepath = pathlib.Path(".")

        if(args.request == ''):
            sys.exit("\nError: Request cannot be empty.")

    if(args.filepath.exists() == False):
        sys.exit(f"\nError: Invalid codebase directory: {args.filepath}")

    print(args)

def main():
    args = parse_args()
    validate_args(args)
    filter_codebase_files(args.filepath)

    #This is where we initialize the Qwen-coder LLM 
    qwen = QwenClient()
    #response = qwen.generate_response(args.prompt)
    #print(response)


if __name__ == '__main__':
    main()
