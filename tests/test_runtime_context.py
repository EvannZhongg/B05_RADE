from agent_core import LLMResponse, Session, ToolCall
from tests.agent_fixtures import EchoTool, MockProvider, make_agent


def test_runtime_context_refreshes_each_model_request_and_does_not_leak_to_next_turn():
    provider = MockProvider([LLMResponse(None, tool_calls=(ToolCall("echo", "echo", {"text": "x"}),)),
                             "finished", "next turn"])
    session = Session()
    agent = make_agent(provider, session, tools=(EchoTool(),))
    values = iter(("remaining: 20", "remaining: 10"))
    agent.run("measure", runtime_context=lambda: next(values))
    assert provider.requests[0].messages[-1].content == "remaining: 20"
    assert provider.requests[1].messages[-1].content == "remaining: 10"
    agent.run("ordinary")
    assert all(not (message.content or "").startswith("remaining:") for message in provider.requests[-1].messages)
