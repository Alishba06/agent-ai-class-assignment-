from agents import  Agent , Runner ,AsyncOpenAI , OpenAIChatCompletionsModel , RunConfig , function_tool
from dotenv import load_dotenv
import os

@function_tool
def get_capital(country: str) -> str:
    capitals = {
        "brazil": "Brasília",
        "pakistan": "Islamabad",
        "france": "Paris",
        "japan": "Tokyo"
    }
    return capitals.get(country.lower(), "Capital not found.")

@function_tool
def get_language(country: str) -> str:
    languages = {
        "brazil": "Portuguese",
        "pakistan": "Urdu",
        "france": "French",
        "japan": "Japanese"
    }
    return languages.get(country.lower(), "Language not found.")

@function_tool
def get_population(country: str) -> str:
    populations = {
        "brazil": "213 million",
        "pakistan": "240 million",
        "france": "67 million",
        "japan": "125 million"
    }
    return populations.get(country.lower(), "Population not found.")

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

agent = Agent(
    name="country_info_bot",
    instructions="Take a country name and use tools to return its capital, language, and population.",
    tools=[get_capital, get_language, get_population]
)

result = Runner.run_sync(agent, input="Tell me about pakistan", run_config=config)
print(result.final_output)
