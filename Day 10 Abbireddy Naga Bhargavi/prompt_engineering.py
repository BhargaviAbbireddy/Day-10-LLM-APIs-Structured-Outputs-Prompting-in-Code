
from pathlib import Path

# Read the prompt template
template = Path("prompt_template.txt").read_text(encoding="utf-8")

# Five sample support tickets
tickets = [
    "I was charged twice for my subscription.",
    "My application is showing an error.",
    "I cannot log in to my account.",
    "I want to know about your services.",
    "My payment was deducted but the order was not confirmed."
]

# Local rule-based demonstration (not a live LLM API)
def classify_ticket(ticket):
    text = ticket.lower()

    if any(word in text for word in ["charged", "payment", "bill", "deducted"]):
        return "Billing"
    elif any(word in text for word in ["error", "crash", "not working", "application"]):
        return "Technical Support"
    elif any(word in text for word in ["log in", "login", "password", "account"]):
        return "Account Access"
    else:
        return "General Inquiry"


results = []

print("PROMPT AND CONTEXT ENGINEERING")
print("\nPrompt template loaded successfully!")
print("\nRunning 5 sample test cases...\n")

for number, ticket in enumerate(tickets, start=1):
    category = classify_ticket(ticket)

    result = (
        f"Test Case {number}\n"
        f"Ticket: {ticket}\n"
        f"Category: {category}\n"
        f"{'-' * 40}\n"
    )

    print(result)
    results.append(result)

# Save test results to a log file
Path("prompt_test_log.txt").write_text(
    "\n".join(results), encoding="utf-8"
)

print("All 5 test cases completed!")
print("Results saved in prompt_test_log.txt")
print("\nNote: This is a local rule-based simulation, not an actual LLM API call.")
