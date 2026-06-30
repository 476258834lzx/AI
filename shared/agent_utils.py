import os


class WebSearch:
    """Web search utility using ZhipuAI.

    Shared by agent_cooperation, agent_plan, and novel agent pipelines.
    The API key can be provided directly or via the ZHIPUAI_API_KEY env var.
    """

    def __init__(self, api_key=None, model="glm-4-plus"):
        from zhipuai import ZhipuAI

        resolved_key = api_key or os.environ.get("ZHIPUAI_API_KEY", "")
        self._client = ZhipuAI(api_key=resolved_key)
        self._model = model
        self._tools = [{
            "type": "web_search",
            "web_search": {
                "enable": True
            }
        }]

    def __call__(self, query):
        messages = [{
            "role": "user",
            "content": query
        }]

        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            tools=self._tools
        )
        return response.choices[0].message.content


def create_ollama_llm(model="qwen3.5:latest", base_url="http://127.0.0.1:11434/v1", **kwargs):
    """Create a ChatOpenAI instance pointing to a local Ollama server.

    Shared by hobby_writer, novel, and other agent pipelines.
    """
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        openai_api_key="ollama",
        model=model,
        base_url=base_url,
        **kwargs,
    )
