import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
ml_api_key = os.getenv("ML_API_KEY")
ml_base_url = os.getenv("ML_BASE_URL")
ml_llm_model_name = os.getenv("ML_LLM_MODEL_NAME")
ml_vlm_model_name = os.getenv("ML_VLM_MODEL_NAME")
ml_text_embed_model_name = os.getenv("ML_TEXT_EMBED_MODEL_NAME")

client = OpenAI(
    api_key=ml_api_key,
    base_url=ml_base_url,
)


def generate_vlm_response(
    system_content: dict,
    user_content: dict
) -> str:
    # TODO(wangjintao): Support streaming response
    completion = client.chat.completions.create(
        model=ml_vlm_model_name,
        messages=[
            system_content,
            user_content
        ],
    )
    return completion.choices[0].message.content


def request_llm():
    pass
