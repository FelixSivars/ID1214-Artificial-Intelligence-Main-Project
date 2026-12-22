
import json
import jsonschema
from ticketgen.config import TICKET_SCHEMA

#Open and store the ticket json schema
with open(TICKET_SCHEMA, "r", encoding="utf-8") as file:
    schema = json.load(file)

def validate_generated_ticket(response):
    """
    This function checks whether the generated ticket follows
    the required structure of ticket_schema.json.
    """

    try:
        jsonschema.validate(response, schema)
        return True
    except jsonschema.ValidationError:
        return False