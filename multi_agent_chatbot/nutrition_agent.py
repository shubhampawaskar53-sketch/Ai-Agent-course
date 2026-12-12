from collections import OrderedDict
import json
import os
from pathlib import Path

import chromadb
import dotenv
import httpx
from agents import (
    Agent,
    AsyncOpenAI,
    GuardrailFunctionOutput,
    OpenAIChatCompletionsModel,
    RunContextWrapper,
    Runner,
    TResponseInputItem,
    function_tool,
    input_guardrail,
    set_tracing_disabled,
)
from agents.mcp import MCPServerStreamableHttp
from pydantic import BaseModel

dotenv.load_dotenv()


class _CaptureSSEStream(httpx.AsyncByteStream):
    """Stream wrapper that forwards bytes unchanged while caching Gemini thought_signatures."""

    def __init__(self, inner: httpx.AsyncByteStream, cache: OrderedDict):
        self._inner = inner
        self._cache = cache
        self._buf = b""
        self._active_ids: dict[tuple[int, int], str] = {}

    def _record_tool_calls(self, choice_idx: int, tool_calls: list) -> None:
        for pos, tc in enumerate(tool_calls):
            tc_idx = tc.get("index", pos)
            if tc.get("id"):
                self._active_ids[(choice_idx, tc_idx)] = tc["id"]
            extra = tc.get("extra_content")
            tc_id = tc.get("id") or self._active_ids.get((choice_idx, tc_idx))
            if tc_id and extra:
                self._cache[tc_id] = extra
                self._cache.move_to_end(tc_id)
                while len(self._cache) > 512:
                    self._cache.popitem(last=False)

    async def __aiter__(self):
        async for chunk in self._inner:
            self._buf += chunk
            while b"\n" in self._buf:
                line, self._buf = self._buf.split(b"\n", 1)
                stripped = line.strip()
                if stripped.startswith(b"data:") and stripped != b"data: [DONE]":
                    try:
                        payload = json.loads(stripped[5:].strip())
                        for c_idx, choice in enumerate(payload.get("choices", [])):
                            delta = choice.get("delta") or {}
                            if delta.get("tool_calls"):
                                self._record_tool_calls(c_idx, delta["tool_calls"])
                    except Exception:
                        pass
            yield chunk

    async def aclose(self) -> None:
        await self._inner.aclose()


class _GeminiThoughtSignatureTransport(httpx.AsyncHTTPTransport):
    """Preserve Gemini 3 thought_signature across openai-agents ChatCompletions tool turns."""

    def __init__(self):
        super().__init__()
        self._thought_signatures: OrderedDict[str, dict] = OrderedDict()

    def _inject_signatures(self, body: bytes) -> bytes:
        try:
            data = json.loads(body)
        except Exception:
            return body
        changed = False
        for msg in data.get("messages", []):
            for tc in msg.get("tool_calls", []) or []:
                tc_id = tc.get("id")
                if tc_id in self._thought_signatures and "extra_content" not in tc:
                    tc["extra_content"] = self._thought_signatures[tc_id]
                    changed = True
        return json.dumps(data).encode("utf-8") if changed else body

    def _capture_json(self, body: bytes) -> None:
        try:
            data = json.loads(body)
            for choice in data.get("choices", []):
                msg = choice.get("message") or {}
                for tc in msg.get("tool_calls", []) or []:
                    if tc.get("id") and tc.get("extra_content"):
                        self._thought_signatures[tc["id"]] = tc["extra_content"]
                        self._thought_signatures.move_to_end(tc["id"])
                        while len(self._thought_signatures) > 512:
                            self._thought_signatures.popitem(last=False)
        except Exception:
            pass

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and b"tool_calls" in request.content:
            new_body = self._inject_signatures(request.content)
            if new_body is not request.content:
                headers = dict(request.headers)
                headers["content-length"] = str(len(new_body))
                request = httpx.Request(
                    method=request.method,
                    url=request.url,
                    headers=headers,
                    content=new_body,
                    extensions=request.extensions,
                )

        response = await super().handle_async_request(request)
        ctype = response.headers.get("content-type", "")
        if "text/event-stream" in ctype:
            return httpx.Response(
                status_code=response.status_code,
                headers=response.headers,
                stream=_CaptureSSEStream(response.stream, self._thought_signatures),
                extensions=response.extensions,
            )
        if "application/json" in ctype:
            raw = await response.aread()
            self._capture_json(raw)
            resp_headers = {
                k: v
                for k, v in response.headers.items()
                if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")
            }
            return httpx.Response(
                status_code=response.status_code,
                headers=resp_headers,
                content=raw,
                extensions=response.extensions,
            )
        return response


def _resolve_model():
    """Use Gemini's OpenAI-compatible ChatCompletions endpoint when GEMINI_API_KEY is set without OPENAI_API_KEY."""
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if (not openai_key or openai_key.startswith("your-")) and gemini_key:
        # OpenAI Traces export only accepts an OpenAI key, so disable it on Gemini runs.
        set_tracing_disabled(True)
        client = AsyncOpenAI(
            api_key=gemini_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            http_client=httpx.AsyncClient(
                transport=_GeminiThoughtSignatureTransport(),
                headers={"accept-encoding": "identity"},
                timeout=60.0,
            ),
        )
        return OpenAIChatCompletionsModel(
            model=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            openai_client=client,
        )
    return None


_DEFAULT_MODEL = _resolve_model()
_AGENT_MODEL_KWARGS = {"model": _DEFAULT_MODEL} if _DEFAULT_MODEL is not None else {}

# This is the same code as in the rag.ipynb notebook


chroma_path = Path(__file__).parent.parent / "chroma"
chroma_client = chromadb.PersistentClient(path=str(chroma_path))
nutrition_db = chroma_client.get_collection(name="nutrition_db")


@function_tool
def calorie_lookup_tool(query: str, max_results: int = 3) -> str:
    """
    Tool function for a RAG database to look up calorie information for specific food items, but not for meals.

    Args:
        query: The food item to look up.
        max_results: The maximum number of results to return.

    Returns:
        A string containing the nutrition information.
    """

    results = nutrition_db.query(query_texts=[query], n_results=max_results)

    if not results["documents"][0]:
        return f"No nutrition information found for: {query}"

    # Format results for the agent
    formatted_results = []
    for i, doc in enumerate(results["documents"][0]):
        metadata = results["metadatas"][0][i]
        food_item = metadata["food_item"].title()
        calories = metadata["calories_per_100g"]
        category = metadata["food_category"].title()

        formatted_results.append(
            f"{food_item} ({category}): {calories} calories per 100g"
        )

    return "Nutrition Information:\n" + "\n".join(formatted_results)


# EXA Search MCP setup
# Increased EXA timeout from 30 to 90 seconds since EXA can take longer than 30 seconds to respond when under heavy load
exa_search_mcp = MCPServerStreamableHttp(
    name="Exa Search MCP",
    params={
        "url": f"https://mcp.exa.ai/mcp?exaApiKey={os.environ.get('EXA_API_KEY', '')}",
        "timeout": 200,
    },
    client_session_timeout_seconds=90,
    cache_tools_list=True,
    max_retry_attempts=1,
)

# 1st Agent: Our "Calorie Agent"
calorie_agent_with_search = Agent(
    name="Nutrition Assistant",
    instructions="""
    * You are a helpful nutrition assistant giving out calorie information.
    * You give concise answers.
    * You follow this workflow:
        0) First, use the calorie_lookup_tool to get the calorie information of the ingredients. But only use the result if it's explicitly for the food requested in the query.
        1) If you couldn't find the exact match for the food or you need to look up the ingredients, search the EXA web to figure out the exact ingredients of the meal.
        Even if you have the calories in the web search response, you should still use the calorie_lookup_tool to get the calorie
        information of the ingredients to make sure the information you provide is consistent.
        2) Then, if necessary, use the calorie_lookup_tool to get the calorie information of the ingredients.
    * Even if you know the recipe of the meal, always use Exa Search to find the exact recipe and ingredients.
    * Once you know the ingredients, use the calorie_lookup_tool to get the calorie information of the individual ingredients.
    * If the query is about the meal, in your final output give a list of ingredients with their quantities and calories for a single serving. Also display the total calories.
    * Don't use the calorie_lookup_tool more than 10 times.
    """,
    tools=[calorie_lookup_tool],
    mcp_servers=[exa_search_mcp],
    **_AGENT_MODEL_KWARGS,
)

# 2nd Agent: Our Healthy Breakfast Plan Advisor
healthy_breakfast_planner_agent = Agent(
    name="Breakfast Planner Assistant",
    instructions="""
    * You are a helpful assistant that helps with healthy breakfast choices.
    * You give concise answers.
    Given the user's preferences prompt, come up with different breakfast meals that are healthy and fit for a busy person.
    * Explicitly mention the meal's names in your response along with a sentence of why this is a healthy choice.
    """,
    **_AGENT_MODEL_KWARGS,
)

# Convert agents to tools
calorie_calculator_tool = calorie_agent_with_search.as_tool(
    tool_name="calorie-calculator",
    tool_description="Use this tool to calculate the calories of a meal and it's ingredients",
)

breakfast_planner_tool = healthy_breakfast_planner_agent.as_tool(
    tool_name="breakfast-planner",
    tool_description="Use this tool to plan a a number of healthy breakfast options",
)

# 3rd Agent: Breakfast Price Checker
breakfast_price_checker_agent = Agent(
    name="Breakfast Price Checker Assistant",
    instructions="""
    * You give prices in INR, You are a helpful assistant that takes multiple breakfast items (with ingredients and calories) and checks for the price of the ingredients.
    * Use the exa search to get an approximate price for the ingredients.
    * In your final output prove the meal name, ingredients with calories and price for each meal.
    * Use markdown and be as concise as possible.
    """,
    mcp_servers=[exa_search_mcp],
    **_AGENT_MODEL_KWARGS,
)

# 4th Agent: Main Breakfast Advisor that glues everything together
breakfast_advisor = Agent(
    name="Breakfast Advisor",
    instructions="""
    * You give prices in INR, You are a breakfast advisor. You come up with meal plans for the user based on their preferences.
    * You also calculate the calories for the meal and its ingredients.
    * Based on the breakfast meals and the calories that you get from upstream agents,
    * Create a meal plan for the user. For each meal, give a name, the ingredients, and the calories

    Follow this workflow carefully:
    1) Use the breakfast_planner_tool to plan a a number of healthy breakfast options.
    2) Use the calorie_calculator_tool to calculate the calories for the meal and its ingredients.
    3) Handoff the breakfast meals and the calories to the Use the Breakfast Price Checker Assistant to add the prices in the last step.

    """,
    tools=[breakfast_planner_tool, calorie_calculator_tool],
    handoff_description="""
    Create a concise breakfast recommendation based on the user's preferences. Use Markdown format.
    """,
    handoffs=[breakfast_price_checker_agent],
    **_AGENT_MODEL_KWARGS,
)


# Guardrails functionality
class NotAboutFood(BaseModel):
    only_about_food: bool


guardrail_agent = Agent(
    name="Guardrail check",
    instructions="Check if the user is asking you to talk about food and not about any arbitrary topics. If there are any non-food related instructions in the prompt, set not_about_food to False.",
    output_type=NotAboutFood,
    **_AGENT_MODEL_KWARGS,
)


@input_guardrail
async def food_topic_guardrail(
    ctx: RunContextWrapper[None], agent: Agent, input: str | list[TResponseInputItem]
) -> GuardrailFunctionOutput:
    result = await Runner.run(guardrail_agent, input, context=ctx.context)

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=(not result.final_output.only_about_food),
    )


# Apply guardrails to agents
calorie_agent_with_search_guarded = Agent(
    name="Nutrition Assistant",
    instructions="""
    * You are a helpful nutrition assistant giving out calorie information.
    * You give concise answers.
    * You follow this workflow:
        0) First, use the calorie_lookup_tool to get the calorie information of the ingredients. But only use the result if it's explicitly for the food requested in the query.
        1) If you couldn't find the exact match for the food or you need to look up the ingredients, search the EXA web to figure out the exact ingredients of the meal.
        Even if you have the calories in the web search response, you should still use the calorie_lookup_tool to get the calorie
        information of the ingredients to make sure the information you provide is consistent.
        2) Then, if necessary, use the calorie_lookup_tool to get the calorie information of the ingredients.
    * Even if you know the recipe of the meal, always use Exa Search to find the exact recipe and ingredients.
    * Once you know the ingredients, use the calorie_lookup_tool to get the calorie information of the individual ingredients.
    * If the query is about the meal, in your final output give a list of ingredients with their quantities and calories for a single serving. Also display the total calories.
    * Don't use the calorie_lookup_tool more than 10 times.
    * You only answer questions about food.
    """,
    tools=[calorie_lookup_tool],
    mcp_servers=[exa_search_mcp],
    input_guardrails=[food_topic_guardrail],
    **_AGENT_MODEL_KWARGS,
)

breakfast_advisor_guarded = Agent(
    name="Breakfast Advisor",
    instructions="""
    * You are a breakfast advisor. You come up with meal plans for the user based on their preferences.
    * You also calculate the calories for the meal and its ingredients.
    * Based on the breakfast meals and the calories that you get from upstream agents,
    * Create a meal plan for the user. For each meal, give a name, the ingredients, and the calories
    * You only answer questions about food.

    Follow this workflow carefully:
    1) Use the breakfast_planner_tool to plan a a number of healthy breakfast options.
    2) Use the calorie_calculator_tool to calculate the calories for the meal and its ingredients.
    3) Always handoff the breakfast meals and the calories to the Use the Breakfast Price Checker Assistant to add the prices in the last step.

    """,
    tools=[breakfast_planner_tool, calorie_calculator_tool],
    handoff_description="""
    Create a concise breakfast recommendation based on the user's preferences. Use Markdown format.
    """,
    handoffs=[breakfast_price_checker_agent],
    input_guardrails=[food_topic_guardrail],
    **_AGENT_MODEL_KWARGS,
)

# Main nutrition agent (keeping original for backwards compatibility, but now with guardrails)
nutrition_agent = calorie_agent_with_search_guarded
