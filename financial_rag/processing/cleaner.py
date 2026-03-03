import re

def clean_json(text: str) -> str:
    if not text:
        return text

    text = text.strip()

    # Remove starting ```json / ```JSON / ``` (case-insensitive)
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)

    # Remove ending ```
    text = re.sub(r"\s*```$", "", text)

    return text.strip()