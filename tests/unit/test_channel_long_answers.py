"""A long answer reaches a channel whole: split by adapters that can, cut (and said so) only where not."""

from types import SimpleNamespace

from rune.agent.run_outcome import cut_off_warning
from rune.channels.registry import ChannelRegistry
from rune.channels.telegram import TelegramAdapter
from rune.daemon.gateway import ChannelGateway


def test_the_gateway_leaves_splitting_to_adapters_that_split():
    registry = ChannelRegistry()
    registry.register(TelegramAdapter(token="0:test", allowed_users=[1]))
    gateway = ChannelGateway(registry)
    answer = "\n\n".join(f"Day {n}: " + "word " * 200 for n in range(10))
    assert gateway._fit_for_channel(answer, "telegram") == answer
    # A channel whose adapter sends one message is still cut to its limit.
    cut = gateway._fit_for_channel(answer, "slack")
    assert len(cut) <= 4000 and cut.endswith("(response truncated)")


def test_an_answer_cut_at_the_output_limit_says_so():
    assert "stopped at the length limit" in cut_off_warning(SimpleNamespace(answer_cut_off=True))
    assert cut_off_warning(SimpleNamespace(answer_cut_off=False)) == ""
    assert cut_off_warning(SimpleNamespace()) == ""


async def test_the_reply_is_the_final_answer_not_every_streamed_preamble(monkeypatch, tmp_path):
    """Preambles streamed before tool calls are not repeated in the reply."""
    from rune.channels.types import IncomingMessage
    from rune.types import CompletionTrace

    class Loop:
        def __init__(self):
            self.listeners = {}
            self._last_answer_text = ""

        def on(self, event, callback):
            self.listeners.setdefault(event, []).append(callback)

        def set_approval_callback(self, callback):
            pass

        def set_ask_user_callback(self, callback):
            pass

        async def run(self, goal, **kwargs):
            for text in ["I'll check the dates. ", "I'll check the dates again. ", "Both rooms are free."]:
                for callback in self.listeners.get("text_delta", []):
                    await callback(text)
            self._last_answer_text = "Both rooms are free."
            return CompletionTrace(reason="completed", final_step=1, total_tokens_used=1)

    monkeypatch.setenv("RUNE_HOME", str(tmp_path))
    monkeypatch.setattr("rune.agent.loop.NativeAgentLoop", Loop)
    gateway = ChannelGateway(ChannelRegistry())
    reply = await gateway._execute_for_message(IncomingMessage(
        channel_id="1", sender_id="1", text="Are the rooms free?", metadata={"channel_name": "telegram"}))
    assert reply == "Both rooms are free."
