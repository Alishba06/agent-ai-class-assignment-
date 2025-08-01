from agents import  Agent , Runner ,AsyncOpenAI , OpenAIChatCompletionsModel , RunConfig
from dotenv import load_dotenv
import os

load_dotenv()

gemini_api_key=os.getenv("GEMINI_API_KEY")

if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is not set in the envirnment variables")


external_client=AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)


model=OpenAIChatCompletionsModel(
    openai_client=external_client,
    model="gemini-2.0-flash",
)

config=RunConfig(
    model=model,
    model_provider=external_client,
    tracing_disabled=True,
)

agent=Agent(
    name="product_suggester",
    instructions="Suggest a product based on the user's health issue. Explain why the product is useful.",
)
result=Runner.run_sync(agent,"I have a cough",run_config=config )

print(result.final_output)