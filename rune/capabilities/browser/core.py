"""Launch and navigate browsers owned by the current run."""

from __future__ import annotations

import asyncio
from typing import Any, cast
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from rune.capabilities.browser.checks import read_controls
from rune.capabilities.browser.session import (
    browser_operation,
    close_browser_sessions,
    current_session,
)
from rune.types import CapabilityResult
from rune.utils.logger import get_logger

log = get_logger(__name__)

# URL validation
_ALLOWED_SCHEMES = frozenset({"http", "https"})


def _validate_browser_url(url: str) -> str | None:
    """Return an error message if *url* should not be navigated to, else None."""
    if not url or not url.strip():
        return "Empty URL"
    try:
        parsed = urlparse(url)
    except Exception:
        return f"Malformed URL: {url}"
    if parsed.scheme not in _ALLOWED_SCHEMES:
        return f"Blocked URL scheme '{parsed.scheme}' — only http/https allowed"
    from rune.safety.site_rules import closed

    return closed(url)


async def _refuse_closed_pages(context: Any, first_page: Any) -> None:
    """Links, redirects and scripts can reach a page the navigate check never saw: Chromium refuses
    them itself. Playwright routing would also do it, but any route turns off the HTTP cache."""
    from rune.safety.site_rules import blocked_url_patterns

    patterns = blocked_url_patterns()

    async def block(page: Any) -> None:
        # Only matching requests pause, so other requests and the cache are untouched.
        # (Network.setBlockedURLs was accepted but did not stop navigations on Chromium 145.)
        try:
            cdp = await context.new_cdp_session(page)

            async def refuse(event: dict[str, Any]) -> None:
                log.info("browser_page_refused", url=str(event.get("request", {}).get("url", ""))[:200])
                try:
                    await cdp.send("Fetch.failRequest", {"requestId": event["requestId"], "errorReason": "BlockedByClient"})
                except Exception as exc:
                    log.debug("browser_refusal_not_sent", error=str(exc)[:200])

            cdp.on("Fetch.requestPaused", lambda event: asyncio.ensure_future(refuse(event)))
            await cdp.send("Fetch.enable", {"patterns": [{"urlPattern": p, "requestStage": "Request"} for p in patterns]})
        except Exception as exc:
            log.warning("browser_block_list_failed", error=str(exc)[:200])

    await block(first_page)
    context.on("page", lambda page: asyncio.ensure_future(block(page)))


async def _get_browser(profile: str | None = None) -> tuple[Any, Any]:
    from rune.cloud.boundary import hosted
    if hosted() and profile == "visible":
        profile = "managed"
    session = current_session()
    async with session.init_lock:
        if profile is not None and profile not in {"managed", "visible"}:
            raise RuntimeError("Attached Chrome requires an authenticated, explicitly selected tab")
        if session.page is not None:
            if session.profile == "native" and session.browser.is_connected():
                from rune.browser.native import select_native_page
                await select_native_page(session)
                return session.browser, session.page
            if session.page.is_closed() and session.browser.is_connected():
                # The followed tab closed: return to the most recent open tab.
                live = [page for context in session.browser.contexts for page in context.pages if not page.is_closed()]
                if live:
                    from rune.capabilities.browser.network import get_network_monitor

                    session.page = live[-1]
                    session.invalidate_evidence()
                    session.needs_observation = True
                    await get_network_monitor().retarget(session.page)
                    return session.browser, session.page
            if session.page.is_closed() or not session.browser.is_connected():
                if profile is None:
                    raise RuntimeError("The browser was closed. Open it again and read fresh element references")
            else:
                # Keep the current page when switching browser entry points.
                return session.browser, session.page
            await session.release_resources()
        if profile is None:
            raise RuntimeError("No browser is open in this run. Use browser_navigate or browser_open first")
        if session.native_host:
            from rune.browser.native import connect_native
            try:
                await connect_native(session)
                return session.browser, session.page
            except BaseException:
                await session.release_resources()
                raise
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            raise RuntimeError("Install rune-ai[browser] and run playwright install chromium") from None
        from rune.config.loader import get_config
        config = get_config().browser
        session.profile = profile
        try:
            session.playwright = await async_playwright().start()
            from rune.cloud.boundary import browser_proxy

            proxy = browser_proxy()
            session.browser = await session.playwright.chromium.launch(
                headless=profile == "managed", chromium_sandbox=True, **({"proxy": proxy} if proxy else {}),
            )
            from rune.capabilities.browser.persistence import new_context

            context = await new_context(
                session.browser, viewport={"width": config.viewport_width, "height": config.viewport_height},
            )
            from rune.capabilities.browser.login import attach

            await attach(context)
            session.page = await context.new_page()
            await _refuse_closed_pages(context, session.page)
            return session.browser, session.page
        except BaseException:
            await session.release_resources()
            raise


def _current_page_hint() -> str:
    """Return a hint about the currently open page for error messages."""
    page = current_session().page
    if page is not None:
        try:
            url = page.url
            if url and url != "about:blank":
                return (
                    f"\n\U0001f4a1 Browser is currently on: {url}\n"
                    f"The name might be a menu item on this site — "
                    f"try browser_find to search the current page."
                )
        except Exception:
            pass
    return ""


async def _close_browser() -> None:
    """Release managed browser resources when the daemon shuts down."""
    await close_browser_sessions()


# Accessibility snapshot (shared utility)
_SNAPSHOT_MAX_CHARS = 6_000  # ~1.5K tokens


async def _accessibility_snapshot(page: Any, selector: str = "") -> str:
    """Generate a compact accessibility tree snapshot from the page."""
    try:
        if selector:
            # Observe the current DOM; an absent scope needs no speculative wait.
            root = page.locator(selector)
            if await root.count() != 1:
                log.debug("a11y_selector_not_found", selector=selector)
                root = page.locator(":root")
        else:
            root = page.locator(":root")
        result = await root.aria_snapshot()
        if not result:
            result = "(empty page)"
        if len(result) > _SNAPSHOT_MAX_CHARS:
            result = result[:_SNAPSHOT_MAX_CHARS] + f"\n... (truncated, {len(result)} total chars)"
        if not selector:
            from urllib.parse import urldefrag, urlsplit

            urls = []
            for frame in page.frames:
                if frame is page.main_frame:
                    continue
                try:
                    url = urldefrag(frame.url)[0]
                    parsed = urlsplit(url)
                except ValueError:
                    continue
                if (parsed.scheme in {"http", "https"} and parsed.hostname and not parsed.username and not parsed.password
                        and url not in urls and len(url) <= 1000 and sum(map(len, urls)) + len(url) <= 1500):
                    urls.append(url)
                if len(urls) == 10:
                    break
            if urls:
                result += "\nEmbedded documents (not read; use web_fetch for relevant content):\n" + "\n".join(urls)
        return result

    except Exception as exc:
        log.warning("a11y_snapshot_failed", error=str(exc))
        try:
            text = await page.inner_text("body")
            return text[:_SNAPSHOT_MAX_CHARS]
        except Exception:
            return "(unable to read page content)"


# Parameter schemas
class BrowserNavigateParams(BaseModel):
    url: str = Field(description="URL to navigate to")
    reload: bool = Field(default=False, description="Reload even if this exact URL is already open. Discards unsaved page state; use only when a refresh is needed.")


class BrowserOpenParams(BrowserNavigateParams):
    url: str = Field(description="URL to open in the conversation's browser")


# Capability implementations
def _track_navigation_status(page: Any) -> None:
    session = current_session()
    if session.navigation_page is page:
        return
    session.navigation_page, session.navigation_response = page, None

    def received(response: Any) -> None:
        if (session.navigation_page is page and response.request.is_navigation_request()
                and response.frame == page.main_frame):
            session.navigation_response = response

    page.on("response", received)


def _navigation_status(page: Any) -> int:
    response = current_session().navigation_response
    return cast(int, response.status) if response is not None and response.url == page.url else 0


def _navigation_error(status: int) -> str | None:
    if status < 400:
        return None
    return (f"The requested page returned HTTP {status}; its requested content is unavailable. "
            "The browser remains on the response page for inspection. Do not treat it as retrieved data. "
            "For access restrictions, stop and report the blocker; do not guess alternate URLs or repeatedly retry.")


@browser_operation
async def browser_navigate(params: BrowserNavigateParams) -> CapabilityResult:
    """Navigate in the conversation's browser, preserving an already open URL."""
    from rune.capabilities.browser.helpers import (
        extract_interactive_elements,
        format_interactive_elements,
        wait_for_dom_settle,
    )

    log.debug("browser_navigate", url=params.url)

    url_err = _validate_browser_url(params.url)
    if url_err:
        return CapabilityResult(success=False, error=url_err)

    try:
        from rune.config import get_config

        profile = "visible" if get_config().browser.default_profile == "visible" else "managed"
        _, page = await _get_browser(profile)
        _track_navigation_status(page)

        # Attach CDP network monitor to capture XHR/fetch API calls
        from rune.capabilities.browser.network import get_network_monitor
        monitor = get_network_monitor()
        await monitor.attach(page)

        skipped = page.url == params.url and not params.reload
        response = None
        if not skipped:
            current_session().invalidate_evidence()
            response = await page.goto(params.url, wait_until="domcontentloaded", timeout=30_000)
            await wait_for_dom_settle(page)
        elements = await extract_interactive_elements(page)
        current_session().needs_observation = False

        status = response.status if response else _navigation_status(page)
        title = await page.title()
        url = page.url

        # Offer captured APIs without steering the model away from an already progressing UI task.
        from rune.capabilities.browser.network import (
            format_api_recipe,
            hybrid_api_enabled,
        )

        json_apis = monitor.get_json_apis() if hybrid_api_enabled() else []
        api_section = ""
        if json_apis:
            api_lines = ["\nData APIs this page called (readable with web_fetch):"]
            for api in json_apis[:5]:
                api_lines.append(f"  {format_api_recipe(api)}")
            api_section = "\n".join(api_lines)
            monitor.mark_reported()

        # Return extracted refs now to avoid a redundant observation round.
        element_section = format_interactive_elements(elements)

        location = f"Already open: {url}" if skipped else f"Navigated to: {url}"
        status_line = f"\nStatus: {status}" if status else ""
        return CapabilityResult(
            success=status < 400,
            error=_navigation_error(status),
            output=(
                f"{location}\nTitle: {title}{status_line}"
                f"{api_section}{element_section}"
            ),
            metadata={
                "url": url,
                "title": title,
                "status": status,
                **({"failure_kind": "http_error"} if status >= 400 else {}),
                "skipped_navigation": skipped,
                "interactive_count": len(elements),
                "observed_controls": await read_controls(page),
            },
        )

    except RuntimeError as exc:
        return CapabilityResult(success=False, error=str(exc))
    except Exception as exc:
        hint = _current_page_hint()
        return CapabilityResult(
            success=False,
            error=f"Navigation failed: {exc}{hint}",
        )


@browser_operation
async def browser_open(params: BrowserOpenParams) -> CapabilityResult:
    """Open a browser for the user, reusing the conversation's page when possible."""
    from rune.capabilities.browser.helpers import (
        extract_interactive_elements,
        format_interactive_elements,
        wait_for_dom_settle,
    )

    log.debug("browser_open", url=params.url)

    url_err = _validate_browser_url(params.url)
    if url_err:
        return CapabilityResult(success=False, error=url_err)

    try:
        _, page = await _get_browser("visible")
        _track_navigation_status(page)

        skipped = page.url == params.url and not params.reload
        response = None
        if not skipped:
            current_session().invalidate_evidence()
            response = await page.goto(params.url, wait_until="domcontentloaded", timeout=30_000)
            await wait_for_dom_settle(page)
        elements = await extract_interactive_elements(page)
        current_session().needs_observation = False

        status = response.status if response else _navigation_status(page)
        title = await page.title()
        url = page.url

        location = f"Already open: {url}" if skipped else f"Opened in Rune browser: {url}"
        status_line = f"\nStatus: {status}" if status else ""
        return CapabilityResult(
            success=status < 400,
            error=_navigation_error(status),
            output=(
                f"{location}\nTitle: {title}{status_line}"
                f"{format_interactive_elements(elements)}"
            ),
            metadata={
                "url": url,
                "title": title,
                "status": status,
                **({"failure_kind": "http_error"} if status >= 400 else {}),
                "profile": current_session().profile,
                "skipped_navigation": skipped,
                "interactive_count": len(elements),
                "observed_controls": await read_controls(page),
            },
        )

    except RuntimeError as exc:
        return CapabilityResult(success=False, error=str(exc))
    except Exception as exc:
        hint = _current_page_hint()
        return CapabilityResult(
            success=False,
            error=f"Browser open failed: {exc}{hint}",
        )
