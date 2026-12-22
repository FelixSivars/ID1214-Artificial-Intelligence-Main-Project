import argparse
import pathlib
import sys
import time

from ticketgen.context_builder import build_context, build_prompt, reprompt_faulty_JSON_Ticket
from ticketgen.indexing.code_index import index_codebase
from ticketgen.indexing.code_search import search
from ticketgen.qwen_client import QwenClient
from ticketgen.ticket_handler import filter_codebase_files
from ticketgen.ticket_validator import validate_generated_ticket

NUMBER_OF_RELEVANT_CODESNIPPETS = 8

def parse_args():
    parser = argparse.ArgumentParser(
                description='AI-supported ticket generation system that reads a natural language request' 
                + '\nand analyses a codebase to produce a structured engineering ticket.',
                epilog='Example: \npython -m ticketgen.cli -r "Python function that calculates the sum of two numbers"',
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

    #Used to benchmark model when switchin between CPU or CUDA based LLM generation
    start = time.time()

    args = parse_args()
    validate_args(args)
    filter_codebase_files(args.filepath)

    #Index the codebase (only changed files are processed again)
    print("Indexing codebase...")
    try:
        index_codebase(args.filepath)
    except NotADirectoryError as e:
        print(f"Could not find directory, Error: {e}")

    #Find the code that is relevant to the request (and print them out for benchmarking)
    hits = search(args.filepath, args.request)
    print("Relevant files:", ", ".join(dict.fromkeys(hit.filename for hit in hits)))

    #Using the code blocks that were found relevant by the indexer we build our prompt with them
    prompt = build_prompt(args.request, build_context(hits))
    print(prompt) #Print the prompt for benchmarking

    #This is where we initialize the Qwen-coder LLM 
    qwen = QwenClient()
    response = qwen.generate_response(prompt)

    #check if the response follows the ticket format, if not, regenerate with response as prompt
    if validate_generated_ticket(response):
        print("Bad ticket, generating new one\n")
        second_pass_prompt = reprompt_faulty_JSON_Ticket(response)
        response = qwen.generate_response(second_pass_prompt)

    print(response)

    # Finally end the timer to benchmark program   
    end = time.time()
    print(f"Execution time: {end - start:.4f} seconds")


if __name__ == '__main__':
    main()