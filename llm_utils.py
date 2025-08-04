from dotenv import load_dotenv
import os
from openai import AzureOpenAI

# Load environment variables from .env (only on first import)
load_dotenv()

# Read environment variables
ENDPOINT_URL = os.getenv("ENDPOINT_URL")
API_KEY = os.getenv("MY_API_KEY")
DEPLOYMENT_MODEL = os.getenv("DEPLOYMENT_MODEL")
API_VERSION = os.getenv("API_VERSION")

if not ENDPOINT_URL or not API_KEY:
    raise ValueError("Missing ENDPOINT_URL or MY_API_KEY in environment")

# Initialize client (safe to reuse across calls)
_client = AzureOpenAI(
    azure_endpoint=ENDPOINT_URL,
    api_key=API_KEY,
    api_version=API_VERSION
)

def get_azure_openai_response(messages, deployment=DEPLOYMENT_MODEL, max_tokens=800, temperature=0.7):
    """
    Calls Azure OpenAI chat completion endpoint.
    Args:
        messages: List of dicts (role/content) per OpenAI API.
        deployment: Model deployment name (default from env).
        max_tokens: Max tokens in response.
        temperature: Sampling temperature.
    Returns:
        Assistant reply as string.
    """
    # Flexible handling of OpenAI/Azure "content" format:
    # If messages is in OpenAI format (string "content"), convert to Azure format if needed
    azure_messages = []
    for m in messages:
        content = m.get("content")
        # If already in Azure format (list of dicts), pass through
        if isinstance(content, list):
            azure_messages.append(m)
        # If content is str, wrap it in Azure's format
        else:
            azure_messages.append({
                "role": m["role"],
                "content": [{"type": "text", "text": content}]
            })

    response = _client.chat.completions.create(
        model=deployment,
        messages=azure_messages,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=1,
        frequency_penalty=0,
        presence_penalty=0
    )
    return response.choices[0].message.content
