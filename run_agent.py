
"""Run the Mini_19 standalone terminal agent."""

import json
from agent.runtime import build_agent


def main():
    try:
        agent = build_agent()
    except Exception as exc:
        raise SystemExit(
            "Could not initialize Mini_19. Check model artifact paths, "
            f"dependencies, and Ollama configuration. Details: {exc}"
        )

    print("Mini_19 secured agent (type 'exit' to quit)")
    print("Available tools: UTC time, local project knowledge, public web search, and public HTTPS page retrieval.")
    print("Retrieved webpage content is scored before the language model can use it.")

    while True:
        try:
            goal = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if goal.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        if not goal:
            continue

        try:
            external_content = input(
                "External content to inspect (press Enter if none): "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        try:
            result = agent.run(
                goal,
                external_content=external_content
            )
        except Exception as exc:
            print("\nAgent: Request could not be processed.")
            print("Diagnostic:", str(exc)[:500])
            continue

        print("\nAgent:")
        print(result.get("response", "No response."))
        print(f"\nStatus: {result['status']}")

        if result.get("detail"):
            print("Diagnostic:", result["detail"])

        if result.get("tool_calls"):
            print(
                "Tool calls:",
                json.dumps(result["tool_calls"], ensure_ascii=False)
            )


if __name__ == "__main__":
    main()
