"""Markdown answers are sent to Telegram as HTML."""

from unittest.mock import AsyncMock

from rune.channels.telegram import TelegramAdapter
from rune.channels.telegram_format import telegram_html, telegram_messages
from rune.channels.types import OutgoingMessage

# Shaped like a real hotel answer.
ANSWER = """**12월 25일 체크인 → 2027년 1월 1일 체크아웃, 7박·2명**으로 이해했어요.

### 이곳을 먼저 추천하는 이유
- **텐진역 도보 5분**: 도심 관광 & 쇼핑.
- **클럽 라운지**
  1. 아침
  2. 저녁

[호텔 공식 안내](https://www.ritzcarlton.com/en/hotels/x?a=1&b=2)"""


def test_a_real_answer_is_telegram_html():
    assert telegram_html(ANSWER) == (
        "<b>12월 25일 체크인 → 2027년 1월 1일 체크아웃, 7박·2명</b>으로 이해했어요.\n\n"
        "<b>이곳을 먼저 추천하는 이유</b>\n\n"
        "• <b>텐진역 도보 5분</b>: 도심 관광 &amp; 쇼핑.\n"
        "• <b>클럽 라운지</b>\n"
        "  1. 아침\n"
        "  2. 저녁\n\n"
        '<a href="https://www.ritzcarlton.com/en/hotels/x?a=1&amp;b=2">호텔 공식 안내</a>'
    )


def test_markup_in_the_text_is_shown_never_obeyed():
    assert telegram_html("a <b>bold</b> & <script>x</script>") == "a &lt;b&gt;bold&lt;/b&gt; &amp; &lt;script&gt;x&lt;/script&gt;"
    assert telegram_html("<div>\nhi\n</div>") == "&lt;div&gt;\nhi\n&lt;/div&gt;"
    # Only http(s), mailto and tg links are kept; others become plain text.
    assert telegram_html('[a](https://e.com/"x") [b](ftp://e.com/f)') == '<a href="https://e.com/%22x%22">a</a> b'


def test_code_quotes_and_tables_keep_their_text():
    assert telegram_html("```py\nif a < b:\n    pass\n```") == '<pre><code class="language-py">if a &lt; b:\n    pass</code></pre>'
    assert telegram_html("> said *this*") == "<blockquote>said <i>this</i></blockquote>"
    assert telegram_html("| a | b |\n|---|---|\n| 1 | 2 |") == "a | b\n1 | 2"
    assert telegram_html("Price watch\nA price went down.") == "Price watch\nA price went down."


def test_long_answers_are_cut_between_blocks_within_the_limit():
    paragraphs = [f"**{n}** " + "word " * 60 for n in range(60)]
    messages = telegram_messages("\n\n".join(paragraphs), 4096)
    assert len(messages) > 1 and all(len(message) <= 4096 for message in messages)
    assert all(message.count("<b>") == message.count("</b>") for message in messages)
    assert "\n\n".join(messages) == telegram_html("\n\n".join(paragraphs))


def test_a_block_longer_than_a_message_goes_as_escaped_text():
    messages = telegram_messages("```\n" + "a<b & c\n" * 1500 + "```", 4096)
    assert len(messages) > 1 and all(len(message) <= 4096 for message in messages)
    assert "<pre>" not in "".join(messages) and "a&lt;b &amp; c" in messages[0]
    assert telegram_messages("&" * 5000, 100) and all(len(m) <= 100 for m in telegram_messages("&" * 5000, 100))
    assert telegram_messages("", 4096) == [] and telegram_messages("hi", 4096) == ["hi"]


async def test_the_adapter_sends_the_formatted_answer():
    adapter = TelegramAdapter(token="0:test", allowed_users=[1])
    adapter._bot = AsyncMock()
    await adapter.send("1", OutgoingMessage(text="**done** & [link](https://e.com)"))
    sent = adapter._bot.send_message.await_args.kwargs
    assert sent["text"] == '<b>done</b> &amp; <a href="https://e.com">link</a>'


def test_bold_closes_before_a_particle_or_inside_cjk_text():
    """The closing ** must work right before a particle (commonmark-spec#650)."""
    assert telegram_html("**`and`**를 사용") == "<b><code>and</code></b>를 사용"
    assert telegram_html("**“하카타역 기준”**로 좁혀") == "<b>“하카타역 기준”</b>로 좁혀"
    assert telegram_html("이것은**“인용”**이다") == "이것은<b>“인용”</b>이다"
    assert telegram_html("「**強調**」です") == "「<b>強調</b>」です"
    # Text with spaces keeps plain CommonMark behaviour.
    assert telegram_html("a **`x`** b and snake_case_name") == "a <b><code>x</code></b> b and snake_case_name"
    assert telegram_html("** not bold **") == "** not bold **"
