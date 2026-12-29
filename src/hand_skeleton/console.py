from datetime import datetime


def say(text: str) -> None:
    """시각을 붙여 즉시 출력."""
    print(f"{datetime.now():%H:%M:%S.%f}"[:-3], text, flush=True)
