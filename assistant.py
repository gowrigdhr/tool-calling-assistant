import os
import time
from dotenv import load_dotenv
from google import genai
from tools import TOOL_REGISTRY, TOOL_SCHEMAS

# Load GEMINI_API_KEY from .env
load_dotenv()

if not os.getenv("GEMINI_API_KEY"):
    raise RuntimeError("Missing GEMINI_API_KEY. Please check your .env file.")

# Fast free-tier model (much lower latency than larger reasoning models)
MODEL =  "gemini-3.5-flash-lite"
client = genai.Client()


def run_assistant() -> None:
    print(f"=== Tool-Calling Assistant ({MODEL}) ===")
    print("Commands: 'reset' to clear history, 'quit' to exit.\n")
    previous_id = None

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            break
        if user_input.lower() == "reset":
            previous_id = None
            print("  [conversation reset]\n")
            continue

        print("  [thinking...]", flush=True)
        t0 = time.perf_counter()
        try:
            interaction = client.interactions.create(
                model=MODEL,
                system_instruction=(
                    "You are a concise, helpful assistant. "
                    "Always use your tools for math calculations and to-do list actions."
                ),
                input=user_input,
                tools=TOOL_SCHEMAS,
                previous_interaction_id=previous_id,
            )
            print(f"  [timing] LLM decision: {time.perf_counter() - t0:.2f}s")
        except Exception as exc:
            print(f"  [API error] {exc}\n")
            continue

        # Handle one or more tool calls in a loop
        while True:
            function_calls = [
                step for step in interaction.steps if step.type == "function_call"
            ]
            if not function_calls:
                break

            results = []
            for call in function_calls:
                fn = TOOL_REGISTRY.get(call.name)
                print(f"  [tool call] {call.name}({call.arguments})")
                output = fn(**call.arguments) if fn else f"Unknown tool: {call.name}"
                print(f"  [tool result] {output}")
                results.append(
                    {
                        "type": "function_result",
                        "name": call.name,
                        "call_id": call.id,
                        "result": output,
                    }
                )

            print("  [generating final reply...]", flush=True)
            t1 = time.perf_counter()
            try:
                interaction = client.interactions.create(
                    model=MODEL,
                    tools=TOOL_SCHEMAS,
                    input=results,
                    previous_interaction_id=interaction.id,
                )
                print(f"  [timing] Final reply: {time.perf_counter() - t1:.2f}s")
            except Exception as exc:
                print(f"  [API error] {exc}\n")
                break

        previous_id = interaction.id
        print(f"Assistant: {interaction.output_text}\n")


if __name__ == "__main__":
    run_assistant()