def encode_chat(user_message: str, system_message: str = None) -> list:
    """
    Build a Llama-3-style chat template token sequence.

    Args:
        user_message: the user's message (string)
        system_message: optional system message (string). If None, use
            "You are a helpful assistant.".

    Returns:
        A list of integer token IDs.
    """
    BEGIN_OF_TEXT = 1
    START_HEADER_ID = 2
    END_HEADER_ID = 3
    EOT_ID = 4

    if system_message is None:
        system_message = "You are a helpful assistant."

    def encode(text):
        return [ord(c) for c in text]

    def header(role):
        return [START_HEADER_ID] + encode(role) + [END_HEADER_ID] + encode("\n\n")

    return (
        [BEGIN_OF_TEXT]
        + header("system") + encode(system_message) + [EOT_ID]
        + header("user") + encode(user_message) + [EOT_ID]
        + header("assistant")
    )