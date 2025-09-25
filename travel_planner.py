import os
import asyncio
import chainlit as cl

from agents import (Agent, Runner, ModelSettings, OpenAIChatCompletionsModel, RunConfig, function_tool, 
                    enable_verbose_stdout_logging, AsyncOpenAI, RunContextWrapper, set_tracing_disabled)

from dotenv import load_dotenv, find_dotenv
from dataclasses import dataclass
from typing import cast

set_tracing_disabled(True)
enable_verbose_stdout_logging()
load_dotenv(find_dotenv())
api_key = os.getenv("GEMINI_API_KEY")

@dataclass
class UserPreferences:
    name: str
    duration_days: int
    destination_region: str
    budget: int    
    interest: str
    nationality: str

# def destination_dynamic_instructions(
#         wrapper: RunContextWrapper[UserPreferences], agent: Agent[UserPreferences]
# ) -> str:
#         return f"""
#     You are a travel planning assistant.
#     The user wants a {wrapper.context.duration_days}-day trip to {wrapper.context.destination_region}
#     focused on {wrapper.context.interest}, with a budget of ${wrapper.context.budget}.
#     Recommend 3 to 5 tourist-friendly and safe destinations that match these preferences.
#     Make sure the destinations are suitable for the budget and the interest provided.
#     """

@cl.on_chat_start
async def handle_chat_start():
    external_client = AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash-exp",
    openai_client=external_client
    )

    config = RunConfig(
    model = model,
    model_provider=external_client,
    tracing_disabled=True,
    # model_settings=ModelSettings(
    #     tool_choice="required",
    #     parallel_tool_calls=True
    #     )
    )

    cl.user_session.set("chat_history", [])
    cl.user_session.set("config", config)

    triage_agent = Agent(
        name="Travel Planner",
        instructions="""
        You are an expert travel planner. You have to start the conversation from the user. User directly communicates
        with you. You have to ask some important questions from the user to plan the trip according to user preferences.
        Ask the following questions from the user ONE BY ONE in a proper sequence means MUST follow the ORDER of the
        questions in which the questions are mentioned here: 
        1. What is your name?
        2. How many days is your trip?
        3. Which region would you like to visit?
        4. What is your travel budget in dollars?
        5. What kind of experience are you interested in? (e.g., history, adventure, relaxation, culture etc)
        6. Which country are you from?
        After collecting ALL the answers, summarize them and say: 
        Thanks! You shared: name, days, region, budget, interest, nationality. Should I find destinations now?
        When user reply with the "YES" or "PROCEED" then say:
        "Great! Let me find you some destinations!" and handoffs to the `destination_agent`.
        While handing off to the `destination_agent`, provide all these `UserPreferences` as a local context.

        Expected Conversation Flow Example: 
        👤: Hi, I want to plan a trip.
        🤖 (Triage Agent): Great! May I have your name?
        👤: Ali
        🤖: How many days would your trip be?
        👤: 5
        🤖: What region or destination are you planning for?
        👤: Europe
        🤖: What's your budget for this trip?
        👤: 2000 dollars
        🤖: What kind of experiences do you enjoy (e.g., nature, history, adventure)?
        👤: History
        🤖: And lastly, what is your nationality?
        👤: Pakistani
        🤖: Got it! Based on your preferences, let me find some destinations for you...
        ➡️ (handoff to Destination Agent)
        It's just a dummy example. Only for understanding the workflow.
        """,
        model="gemini-2.0-flash-exp",
        handoffs=[]
    )

    # destination_agent = Agent[UserPreferences](
    # name="Destination Agent",
    # instructions=destination_dynamic_instructions,
    # model="gemini-2.5-flash"
    # )

    cl.user_session.set("agent", triage_agent)

@cl.on_message
async def handle_message(message: cl.Message):
    """Process incoming messages and generate responses."""
    # Send a thinking message
    msg = cl.Message(content="Thinking...")
    await msg.send()

    agent: Agent = cast(Agent, cl.user_session.get("agent"))
    config: RunConfig = cast(RunConfig, cl.user_session.get("config"))

    # Retrieve the chat history from the session.
    history = cl.user_session.get("chat_history") or []

    # Append the user's message to the history.
    history.append({"role": "user", "content": message.content})

    # prefs = UserPreferences(
    #     budget=2000,
    #     duration_days=5,
    #     destination_region="Europe",
    #     interest="history"
    # )

    try:
        print("\n[CALLING_AGENT_WITH_CONTEXT]\n", history, "\n")
        result = Runner.run_sync(starting_agent=agent, 
                                 input=history, 
                                 run_config=config,
        )

        # chat_history = result.to_input_list()
        # user_inputs = [msg["content"] for msg in chat_history if msg["role"] == "user"]

        # if len(user_inputs) >= 6:
        #     prefs = UserPreferences(
        #     name=user_inputs[0],
        #     duration_days=int(user_inputs[1]),
        #     destination_region=user_inputs[2],
        #     budget=int(user_inputs[3]),
        #     interest=user_inputs[4],
        #     nationality=user_inputs[5]
    # )

        response_content = result.final_output

        # Update the thinking message with the actual response
        msg.content = response_content
        await msg.update()

        # Update the session with the new history.
        cl.user_session.set("chat_history", result.to_input_list())

        # Optional: Log the interaction
        print(f"User: {message.content}")
        print(f"Assistant: {response_content}")

        # print("Extracted User Inputs:", user_inputs)
        # print("Built Preferences:", prefs)


    except Exception as e:
        msg.content = f"Error: {str(e)}"
        await msg.update()
        print(f"Error: {str(e)}")

    



