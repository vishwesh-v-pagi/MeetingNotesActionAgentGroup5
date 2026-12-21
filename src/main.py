import os
import json
import argparse
from pathlib import Path
from typing import Optional, List, Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from pydantic import BaseModel, Field


# ==================================================
# STEP 1: CONFIGURATION=
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

load_dotenv(PROJECT_ROOT / ".env")

TRANSCRIPT_FILE = PROJECT_ROOT / "meeting.txt"
OUTPUT_FILE = PROJECT_ROOT / "action_items.json"

API_KEY = os.getenv("OPENAI_API_KEY")
MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
BASE_URL = os.getenv("OPENAI_BASE_URL")

if not API_KEY:
    raise ValueError("OPENAI_API_KEY is missing from your .env file.")

model_settings = {
    "model": MODEL_NAME,
    "api_key": API_KEY,
    "temperature": 0,
}

if BASE_URL:
    model_settings["base_url"] = BASE_URL

model = ChatOpenAI(**model_settings)


# ==================================================
# STEP 2: DEFINE STRUCTURED OUTPUT
# ==================================================

class ActionItem(BaseModel):

    task: str = Field(
        description="Task that needs to be completed"
    )

    owner: Optional[str] = Field(
        description="Person responsible for the task"
    )

    deadline: Optional[str] = Field(
        description="Latest agreed deadline, or null"
    )

    status: Literal["Confirmed", "Tentative", "Pending"] = Field(
        description="Whether the task is confirmed, tentative, or pending"
    )

    dependency: Optional[str] = Field(
        description="Something required before the task can be completed"
    )


class MeetingAnalysis(BaseModel):

    action_items: List[ActionItem]

    pending_decisions: List[str]

    meeting_summary: str


structured_model = model.with_structured_output(MeetingAnalysis)


# ==================================================
# STEP 3: LOAD MEETING TRANSCRIPT
# ==================================================

def load_transcript():

    if not TRANSCRIPT_FILE.exists():
        raise FileNotFoundError(
            f"Meeting transcript not found: {TRANSCRIPT_FILE}"
        )

    transcript = TRANSCRIPT_FILE.read_text(
        encoding="utf-8"
    ).strip()

    if not transcript:
        raise ValueError("meeting.txt is empty.")

    return transcript


# ==================================================
# STEP 4: ANALYZE MEETING WITH OPENAI
# ==================================================

def model_input(transcript):

    system_prompt = """
You are an expert meeting analysis assistant.

Analyze the meeting transcript and extract accurate
structured information.

INSTRUCTIONS:

1. Extract actual action items.
2. Identify the responsible person.
3. Identify the latest agreed deadline.
4. Use null when a deadline is missing.
5. Use null when an owner is unclear.
6. Identify dependencies.
7. Recognize changes in responsibilities.
8. Recognize changes in deadlines.
9. Distinguish confirmed tasks from tentative tasks.
10. Identify unresolved decisions.
11. Do not invent information.
12. Do not confuse suggestions with assigned tasks.

STATUS RULES:

Confirmed:
The task and its responsibility have been clearly agreed upon.

Tentative:
The task is assigned, but the commitment or deadline
is uncertain.

Pending:
The proposed task has not been approved or assigned.

DEADLINE RULES:

If a deadline changes, use the latest explicitly
accepted deadline.

If a deadline is suggested but not accepted,
do not treat it as confirmed.

Preserve relative deadlines such as "next Friday"
rather than guessing calendar dates.

Include unassigned proposals in pending_decisions
rather than treating them as confirmed action items.
"""

    response = structured_model.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=transcript)
    ])

    return response


def extract_action_items(transcript):

    print("\nAnalyzing meeting transcript...")

    result = model_input(transcript)

    print("Meeting analysis completed!")

    return result


# ==================================================
# STEP 5: DISPLAY MEETING ANALYSIS
# ==================================================

def display_results(result):

    print("\n" + "=" * 60)
    print("MEETING ACTION ITEMS")
    print("=" * 60)

    if not result.action_items:
        print("No action items identified.")

    for i, item in enumerate(result.action_items, start=1):

        print(f"\nACTION ITEM {i}")
        print("-" * 40)

        print(f"Task       : {item.task}")
        print(f"Owner      : {item.owner or 'Not Assigned'}")
        print(f"Deadline   : {item.deadline or 'Not Specified'}")
        print(f"Status     : {item.status}")
        print(f"Dependency : {item.dependency or 'None'}")

    print("\n" + "=" * 60)
    print("PENDING DECISIONS")
    print("=" * 60)

    if not result.pending_decisions:
        print("No pending decisions identified.")

    for decision in result.pending_decisions:
        print(f"- {decision}")

    print("\n" + "=" * 60)
    print("MEETING SUMMARY")
    print("=" * 60)

    print(result.meeting_summary)


# ==================================================
# STEP 6: SAVE ANALYSIS TO JSON
# ==================================================

def save_results(result):

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:

        json.dump(
            result.model_dump(),
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nResults saved to {OUTPUT_FILE.name}")


# ==================================================
# STEP 7: LOAD SAVED MEETING DATA
# ==================================================

def load_facts():

    with OUTPUT_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


# ==================================================
# STEP 8: BUILD CHATBOT MESSAGES
# ==================================================

def build_messages(history, facts):

    system_prompt = f"""
You are a helpful AI meeting assistant.

Your job is to answer questions about the meeting.

IMPORTANT RULES:

1. Answer only using the provided meeting data.
2. Do not invent facts.
3. Do not assume missing deadlines.
4. Clearly identify pending decisions.
5. Explain task dependencies when relevant.
6. If information is unavailable, say so.
7. Keep answers clear and conversational.
8. Do not claim tentative deadlines are confirmed.
9. If the user asks for all action items, list them clearly.

MEETING DATA:

{json.dumps(facts, ensure_ascii=False, indent=2)}
"""

    return [
        SystemMessage(content=system_prompt),
        *history
    ]


# ==================================================
# STEP 9: ASK CHATBOT
# ==================================================

def ask(question, history, facts):

    messages = build_messages(
        history + [HumanMessage(content=question)],
        facts
    )

    response = model.invoke(messages)

    return response.content


# ==================================================
# STEP 10: START INTERACTIVE CHATBOT
# ==================================================

def start_chatbot(facts, initial_question=None):

    history = []

    print("\n" + "=" * 60)
    print("MEETING ACTION CHATBOT")
    print("=" * 60)

    print("\nYou can now ask questions about your meeting.")
    print("Type 'exit' or 'quit' to stop.\n")

    if initial_question:
        try:
            answer = ask(initial_question, history, facts)
            print(f"Assistant: {answer}\n")
        except Exception as error:
            print(f"Chatbot error: {error}")
        return

    while True:

        try:
            question = input("You: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not question:
            continue

        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        try:
            answer = ask(question, history, facts)

            history.append(HumanMessage(content=question))
            history.append(AIMessage(content=answer))

            print(f"\nAssistant: {answer}\n")

        except Exception as error:
            print(f"\nChatbot error: {error}\n")


# ==================================================
# STEP 11: MAIN APPLICATION
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="AI Meeting Analysis and Chatbot"
    )

    parser.add_argument(
        "question",
        nargs="*",
        help="Ask one question instead of starting interactive chat"
    )

    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Reuse existing action_items.json without analyzing again"
    )

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("AI MEETING ASSISTANT")
    print("=" * 60)

    try:

        # Analyze transcript unless reusing saved results
        if args.reuse:

            if not OUTPUT_FILE.exists():
                print("No saved analysis found.")
                print("Run without --reuse first.")
                return

            print("\nLoading previous meeting analysis...")

        else:

            transcript = load_transcript()

            result = extract_action_items(transcript)

            display_results(result)

            save_results(result)

        # Load structured meeting information
        facts = load_facts()

        # Automatically launch chatbot
        initial_question = " ".join(args.question) if args.question else None

        start_chatbot(facts, initial_question)

    except Exception as error:
        print(f"\nApplication error: {error}")


if __name__ == "__main__":
    main()