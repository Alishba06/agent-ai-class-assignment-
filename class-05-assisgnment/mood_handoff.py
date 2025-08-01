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


# Agent 1: Mood Detector
mood_detector = Agent(
    name="mood_detector",
    instructions="Analyze the user's message and detect their mood (e.g. happy, sad, stressed, angry, excited, etc.). Just return the mood as a one-word response."
)

# Agent 2: Activity Suggester
activity_suggester = Agent(
    name="activity_suggester",
    instructions="If the mood is sad or stressed, suggest a helpful and positive activity. Otherwise, say no suggestion is needed."
)

mood_result=Runner.run_sync(mood_detector, "feeling good today" , run_config=config)
detected_mood = mood_result.final_output.strip().lower()
print(f"🧠 Detected Mood: {detected_mood}")

if "sad" in detected_mood or "stressed" in detected_mood:
    activity_result = Runner.run_sync(activity_suggester, input=detected_mood, run_config=config)
    print("💡 Suggested Activity:")
    print(activity_result.final_output)
else:
    print("✅ Mood is positive. No activity suggestion needed.")