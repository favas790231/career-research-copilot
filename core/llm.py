import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from groq import RateLimitError

load_dotenv()

PRIMARY_MODEL = "openai/gpt-oss-120b"
FALLBACK_MODEL = "openai/gpt-oss-20b"


def get_llm(temperature: float = 0, structured_schema=None):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Check your .env file in the project root.")

    primary = ChatGroq(
        model=PRIMARY_MODEL,
        temperature=temperature,
        api_key=api_key,
        max_retries=0,
    )
    fallback = ChatGroq(
        model=FALLBACK_MODEL,
        temperature=temperature,
        api_key=api_key,
        max_retries=0,
    )

    if structured_schema is not None:
        primary = primary.with_structured_output(structured_schema)
        fallback = fallback.with_structured_output(structured_schema)

    return primary.with_fallbacks(
        [fallback],
        exceptions_to_handle=(RateLimitError,),
    )