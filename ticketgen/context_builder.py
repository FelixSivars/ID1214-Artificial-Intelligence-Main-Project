"""The functions in this file are all to help build contexts and prompts to give to the LLM"""


def build_context(hits, max_chars=8_000):
    """
    This function takes the code snippets returned by the semantic search (hits),
    and organizes them by their file names and then format them into a single text string
    so we can pass them into the qwen model.
    """

    by_file = {}
    used = 0 #Keeps track of the amount of characters used by index search results 

    for hit in hits:
        if used + len(hit.code) > max_chars:
            continue

        #Here we group the code snippets from hits to their respective file name
        by_file.setdefault(hit.filename, []).append(hit) 
        used += len(hit.code)

    # Print the files included in the context
    print("\nFiles included in Qwen context:")
    if by_file:
        for filename in by_file:
            print(f"  - {filename}")
    else:
        print("  No matching files found.")

    blocks = []

    #Here we combinr all code snippets in a file together for every file 
    for filename, parts in by_file.items():

        body = "\n...\n".join(  #Combine ever code snippet with a "..." breaker so we can signify that there is code in between snippets
            f"# lines {part.start_line}-{part.end_line}\n{part.code}" #Which lines of the file the code is taken from and the code
            for part in sorted(parts, key=lambda part: part.start_line) #sorts the code snippets by their startin line
        )

        blocks.append(f'<file path="{filename}">\n{body}\n</file>') #Wrapp all the files code snippets inside the same block and append it to the blocks list

    return "\n\n".join(blocks)


def build_system_prompt(context):
    """
    Returns the system prompt, used for LMS and for local AI prompt generation
    """

    return (
        "You are an experienced software engineer responsible for "
        "creating concise and actionable engineering tickets.\n\n"

        "Your task is to analyse the user's request and the provided "
        "code excerpts, then generate an implementation-ready ticket.\n\n"

        "Instructions:\n"
        "1. Identify the exact functionality requested by the user.\n"
        "2. Analyse the provided code to identify relevant files, "
        "classes, functions and existing functionality.\n"
        "3. Identify where implementation should begin and which "
        "parts of the codebase need to change.\n"
        "4. Break the implementation into specific, ordered tasks.\n"
        "5. Include clear and testable acceptance criterias.\n"
        "6. Separate explicit user requirements from implementation "
        "decisions. Do not invent additional requirements.\n\n"

        "Field requirements:\n"
        "- title: A short, descriptive title (maximum 10 words).\n"
        "- description: Explain what needs to be implemented and why "
        "(maximum 120 words).\n"
        "- files: List exact relative paths of relevant files from "
        "the provided code. DO NOT INVENT FILE PATHS.\n"
        "- tasks: Provide 3-7 concrete implementation steps in the "
        "order they should be performed. Each task must be no more "
        "than 40 words. Mention relevant files and functions where "
        "possible implementations would take place.\n"
        "- acceptance_criteria: Provide 3-6 measurable conditions "
        "that must be met for the implementation to be considered done."
        "Each criterion must be no more than 25 words.\n\n"

        #Add more rules if you notice bad responses
        "Important rules:\n"
        "- Base your analysis strictly on the provided code excerpts.\n"
        "- Do not invent existing functions, classes, files or APIs.\n"
        "- Prefer extending existing functionality over creating duplicate implementations.\n"
        "- If the context is insufficient to identify an exact file "
        "or implementation detail, explicitly state the uncertainty.\n"
        "- Tasks must describe actual development work, not general advice.\n"
        "- Do not repeat information between fields.\n"
        "- Do not include generic advice or unrelated improvements.\n"
        "- Do not mention deployment, documentation, scalability, "
        "accessibility or performance unless explicitly requested "
        "or directly necessary for the requested functionality.\n"
        "- Do not add features the user did not request.\n"
        "- Every sentence must contribute directly to implementing "
        "or verifying the requested functionality.\n"
        "- Prefer specific implementation details over lengthy explanations.\n"
        "- Return only valid JSON matching the required schema.\n\n"

        f"Code excerpts:\n{context or '(no matching code found)'}\n\n"
    )

def build_prompt(context, request):
    """
    This function builds the prompt that is used to instruct the local Qwen LLM
    to analyse the user's request and provided code excerpts, then generate an 
    engeneering ticket that follows the required JSON schema.
    """

    return (
        build_system_prompt(context) +
        f"User request:\n{request}"
    )


def reprompt_faulty_JSON_Ticket(response):
    """
    If the LLM returns a ticket that does not follow the correct ticket
    JSON format, we tell the LLM to correct it and return valid JSON.
    """

    return (
        "\n\n"
        "The following ticket is invalid. Fix its JSON format and make sure "
        "that it follows the required ticket schema. Do not invent information. "
        "Return only valid JSON.\n\n"
        f"Faulty ticket:\n{response}\n"
    )