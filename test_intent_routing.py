
def route_intent(query):
    query = query.lower()

    # FAQ 5: Suspicious or unauthorized withdrawal
    suspicious_keywords = [
        "don't recognize",
        "do not recognize",
        "unrecognized",
        "unauthorized",
        "suspicious",
        "didn't make",
        "did not make",
        "didn't authorize",
        "did not authorize",
        "i never took out this money",
        "i didn't make this withdrawal",
        "i did not make this withdrawal"
    ]

    for keyword in suspicious_keywords:
        if keyword in query:
            return "FAQ 5"

    # FAQ 1: Failed or pending ATM withdrawal
    failed_withdrawal_keywords = [
        "cash never came out",
        "didn't dispense cash",
        "did not dispense cash",
        "atm withdrawal is still pending",
        "account was charged",
        "failed atm withdrawal",
        "machine took my money but gave me nothing",
        "cash withdrawal taking so long",
        "withdrawal taking too long"
    ]

    for keyword in failed_withdrawal_keywords:
        if keyword in query:
            return "FAQ 1"

    return "NEEDS_RETRIEVAL"



test_cases = [
    # FAQ 1: Failed or pending ATM withdrawal
    ("The cash never came out but my account was charged", "FAQ 1"),
    ("My ATM withdrawal is still pending", "FAQ 1"),
    ("I had a failed ATM withdrawal", "FAQ 1"),

    # FAQ 5: Suspicious or unauthorized withdrawal
    ("There is a withdrawal I don't recognize", "FAQ 5"),
    ("Someone made an unauthorized withdrawal", "FAQ 5"),
    ("I see a suspicious ATM transaction", "FAQ 5"),

    # Fallback: Neither category clearly matches
    ("How do I open a savings account?", "NEEDS_RETRIEVAL"),
    
    # Additional paraphrases to test
    ("The machine took my money but gave me nothing", "FAQ 1"),
    ("I never took out this money", "FAQ 5"),
    ("Why is my cash withdrawal taking so long?", "FAQ 1"),
    ("There is an ATM transaction I didn't make", "FAQ 5"),
    ("Can you explain my bank statement?", "NEEDS_RETRIEVAL"),
    
    # Edge cases
    ("What is my ATM withdrawal limit?", "NEEDS_RETRIEVAL"),
    ("I don't remember withdrawing this money", "FAQ 5"),
    ("I tried withdrawing cash, but I don't recognize the transaction", "FAQ 5"),


]


for query, expected in test_cases:
    actual = route_intent(query)

    status = "PASS" if actual == expected else "FAIL"

    print(f"{status} | Query: {query}")
    print(f"       Expected: {expected} | Actual: {actual}")
    print()
