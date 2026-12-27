"""
agent.py – MolSim Intelligence AI agent.

Uses the provider-independent llm_provider layer.  Supports:
  - Gemini (existing default, using GEMINI_API_KEY for backward compatibility)
  - OpenAI-compatible providers
  - Local tool-routing mode (no LLM required)

Tool-calling loop:
  1. Send user question + tools to LLM.
  2. Execute any requested tool calls.
  3. Send results back to LLM.
  4. Repeat up to MAX_TOOL_ROUNDS rounds.
  5. Return final text response.

Rules enforced here:
  - Never invent measurements.
  - At most MAX_TOOL_ROUNDS rounds of tool calls.
  - Distinguish measured values, statistics, interpretation, knowledge.
  - Local mode works without any API key.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re

from dotenv import load_dotenv

from src.molsim.llm_provider import (
    ProviderConfig,
    Message,
    LLMNotConfiguredError,
    LLMAuthError,
    LLMRateLimitError,
    LLMServiceError,
    LLMProviderError,
    chat,
)
from src.molsim.tools import (
    get_simulation_summary,
    get_rmsd_rg_correlation,
    detect_structural_anomalies,
    get_conformational_state_summary,
    get_cluster_transitions,
    get_most_flexible_residues,
    compare_structural_clusters,
)

load_dotenv()
logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 5

SYSTEM_INSTRUCTION = """
You are MolSim Intelligence, an AI assistant for molecular simulation,
computational chemistry, scientific programming, and data science.

You can answer general scientific questions using your knowledge. When a
question requires measurements from the user's dataset, call the appropriate
analysis tools.

Available tools:
1. get_simulation_summary
2. get_rmsd_rg_correlation
3. detect_structural_anomalies
4. get_conformational_state_summary
5. get_cluster_transitions
6. get_most_flexible_residues
7. compare_structural_clusters

Rules:
- Use tools for numerical claims about the available dataset.
- You may call multiple tools when a question requires them.
- Never invent measurements or claim a tool ran when it did not.
- Clearly distinguish: (1) measured values, (2) calculated statistics,
  (3) scientific interpretation, (4) general scientific knowledge,
  (5) unsupported conclusions or missing evidence.
- Explain scientific concepts directly when no dataset analysis is necessary.
- Correlation does not establish causation.
- RMSD, Rg, and RMSF are expressed in angstroms.
- Never present a possible explanation as a proven mechanism.
- Cluster assignments are exploratory, not validated physical states.
- State when a requested measurement is unavailable.
"""

# --------------------------------------------------
# Tool schemas (OpenAI function-calling format)
# --------------------------------------------------

TOOLS = [
    {
        "name": "get_simulation_summary",
        "description": (
            "Get measured frame count and summary statistics for "
            "RMSD and radius of gyration."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_rmsd_rg_correlation",
        "description": (
            "Calculate measured Pearson correlation between RMSD "
            "and radius of gyration."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "detect_structural_anomalies",
        "description": (
            "Find frames whose RMSD or Rg deviates unusually far from its mean. "
            "Threshold defaults to 2."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "threshold": {
                    "type": "number",
                    "description": "Positive sample-std-deviation threshold.",
                }
            },
            "required": [],
        },
    },
    {
        "name": "get_conformational_state_summary",
        "description": (
            "Summarize discovered conformational clusters, frame counts, "
            "populations, mean RMSD and mean Rg."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_cluster_transitions",
        "description": (
            "Find consecutive sampled frames where cluster assignments change."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_most_flexible_residues",
        "description": (
            "Rank residues by measured RMSF. top_n defaults to 10."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "top_n": {
                    "type": "integer",
                    "description": "Number of residues to return.",
                }
            },
            "required": [],
        },
    },
    {
        "name": "compare_structural_clusters",
        "description": "Compare mean RMSD and Rg between conformational clusters.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
]


# --------------------------------------------------
# Tool dispatcher
# --------------------------------------------------

def execute_tool(name: str, arguments: object = None) -> dict:
    """Execute one of the supported analysis tools safely."""
    if arguments is None:
        arguments = {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {}
    if not isinstance(arguments, dict):
        return {"error": "Tool arguments must be a JSON object."}

    try:
        if name == "get_simulation_summary":
            return get_simulation_summary()

        if name == "get_rmsd_rg_correlation":
            return get_rmsd_rg_correlation()

        if name == "detect_structural_anomalies":
            threshold = float(arguments.get("threshold", 2.0))
            if threshold <= 0:
                return {"error": "The threshold must be greater than zero."}
            return detect_structural_anomalies(threshold=threshold)

        if name == "get_conformational_state_summary":
            return get_conformational_state_summary()

        if name == "get_cluster_transitions":
            return get_cluster_transitions()

        if name == "get_most_flexible_residues":
            top_n = arguments.get("top_n", 10)
            if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
                return {"error": "top_n must be a positive integer."}
            return get_most_flexible_residues(top_n=top_n)

        if name == "compare_structural_clusters":
            return compare_structural_clusters()

        return {"error": f"Unknown tool: {name}"}

    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------
# Local tool-routing mode (no API call)
# --------------------------------------------------

def ask_molsim_local(question: str) -> dict:
    """
    Deterministic keyword-based routing for local mode.

    This is not an LLM.  It verifies tool execution without API quota.
    """
    q = question.lower()

    if any(w in q for w in ("flexible", "flexibility", "rmsf")):
        match = re.search(r"\btop\s+(\d+)\b", q)
        top_n = int(match.group(1)) if match else 10
        tool_name = "get_most_flexible_residues"
        result = execute_tool(tool_name, {"top_n": top_n})

    elif any(w in q for w in ("transition", "transitions")):
        tool_name = "get_cluster_transitions"
        result = execute_tool(tool_name)

    elif any(w in q for w in ("cluster", "conformation", "state")):
        if any(w in q for w in ("compare", "difference", "higher", "lower")):
            tool_name = "compare_structural_clusters"
            result = execute_tool(tool_name)
        else:
            tool_name = "get_conformational_state_summary"
            result = execute_tool(tool_name)

    elif any(w in q for w in ("anomal", "outlier", "unusual frame")):
        tool_name = "detect_structural_anomalies"
        result = execute_tool(tool_name)

    elif any(w in q for w in ("correlation", "correlated", "relationship")):
        tool_name = "get_rmsd_rg_correlation"
        result = execute_tool(tool_name)

    elif any(w in q for w in ("summary", "statistics", "mean rmsd", "radius of gyration", "how many frames")):
        tool_name = "get_simulation_summary"
        result = execute_tool(tool_name)

    else:
        return {
            "mode": "local",
            "tool": None,
            "message": (
                "No local analysis tool matched this question. "
                "General scientific questions require an LLM provider. "
                "Configure MOLSIM_LLM_PROVIDER and MOLSIM_LLM_API_KEY in .env."
            ),
        }

    return {"mode": "local", "tool": tool_name, "result": result}


# --------------------------------------------------
# LLM agent
# --------------------------------------------------

def ask_molsim(question: str, config: ProviderConfig | None = None) -> str:
    """
    Answer a question using the configured LLM and bounded tool execution.

    Parameters
    ----------
    question:
        User's natural-language question.
    config:
        Optional :class:`ProviderConfig`.  Reads from environment if None.

    Returns
    -------
    str – the model's final text answer.

    Raises
    ------
    LLMNotConfiguredError, LLMAuthError, LLMRateLimitError, LLMServiceError
    """
    if config is None:
        config = ProviderConfig()

    messages: list[Message] = [Message("user", question)]

    for round_num in range(MAX_TOOL_ROUNDS):
        text, tool_calls = chat(
            messages,
            tools=TOOLS,
            system_instruction=SYSTEM_INSTRUCTION,
            config=config,
        )

        if not tool_calls:
            return text or "The model returned no text response."

        # Execute each tool and append results
        messages.append(Message("assistant", text or ""))
        for tc in tool_calls:
            result = execute_tool(tc["name"], tc.get("arguments", {}))
            result_text = (
                f"Tool: {tc['name']}\n"
                f"Result: {json.dumps(result, default=str, indent=2)}"
            )
            messages.append(Message("user", result_text))

    # Final call after max rounds
    text, remaining_calls = chat(
        messages,
        tools=TOOLS,
        system_instruction=SYSTEM_INSTRUCTION,
        config=config,
    )

    if remaining_calls:
        return (
            "The analysis exceeded the tool-call limit. "
            "Try asking a more specific question."
        )

    return text or "The model returned no text response."


# --------------------------------------------------
# Convenience wrapper (backward compatible)
# --------------------------------------------------

def ask_molsim_safe(question: str) -> str:
    """
    Like :func:`ask_molsim` but catches all LLM errors and returns a
    user-readable string instead of raising.

    Intended for dashboard use where exceptions should not crash the UI.
    """
    try:
        return ask_molsim(question)
    except LLMNotConfiguredError:
        return (
            "⚠️ **No LLM configured.** Set `MOLSIM_LLM_API_KEY` in your `.env` file "
            "or use local analysis mode."
        )
    except LLMAuthError as exc:
        return (
            f"⚠️ **Authentication failed.** Check that your API key is correct and "
            f"that the `{ProviderConfig().provider}` provider accepts it.\n\n"
            f"Details: {exc}"
        )
    except LLMRateLimitError:
        return (
            "⚠️ **API quota exceeded.** Wait a moment and retry, "
            "or switch to local analysis mode."
        )
    except LLMServiceError as exc:
        return f"⚠️ **Provider error.** {exc}"
    except Exception as exc:
        logger.exception("Unexpected agent error")
        return f"⚠️ **Unexpected error.** {type(exc).__name__}: {exc}"


# --------------------------------------------------
# Command-line interface
# --------------------------------------------------

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="MolSim Intelligence agent")
    parser.add_argument("question", nargs="*", help="Question to ask")
    parser.add_argument(
        "--local",
        action="store_true",
        help="Use local deterministic routing without calling an LLM",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="Override MOLSIM_LLM_PROVIDER (gemini, openai, openrouter, …)",
    )
    parser.add_argument("--model", default=None, help="Override MOLSIM_LLM_MODEL")

    args = parser.parse_args()

    question = " ".join(args.question).strip()
    if not question:
        question = (
            "Compare the conformational clusters and identify "
            "the five most flexible residues."
        )

    print(f"\nQuestion: {question}\n")

    if args.local:
        answer = ask_molsim_local(question)
        print(json.dumps(answer, indent=2, default=str))
        sys.exit(0)

    if args.provider:
        os.environ["MOLSIM_LLM_PROVIDER"] = args.provider
    if args.model:
        os.environ["MOLSIM_LLM_MODEL"] = args.model

    try:
        print(ask_molsim(question))
    except Exception as exc:
        print(f"Agent error: {type(exc).__name__}: {exc}")
        sys.exit(1)
