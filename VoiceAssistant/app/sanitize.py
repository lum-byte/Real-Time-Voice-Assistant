def sanitize_for_tts(text: str) -> str:
    if not text:
        return ""

    text = str(text)

    # remove markdown
    text = text.replace("**", "")
    text = text.replace("*", "")

    # flatten numbered lists
    text = text.replace("1.", "First,")
    text = text.replace("2.", "Second,")
    text = text.replace("3.", "Third,")
    text = text.replace("4.", "Fourth,")
    text = text.replace("5.", "Fifth,")

    # semantic fixes
    text = text.replace("C++", "C plus plus")
    text = text.replace("Disney+", "Disney Plus")

    # remove newlines
    text = text.replace("\n", " ")

    # collapse spaces
    text = " ".join(text.split())

    return text.strip()

