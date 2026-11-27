import time

from litellm import completion
from litellm.exceptions import APIError, AuthenticationError, RateLimitError
from shared.config import llm_route, settings



def openrouter_extra_body(reasoning_effort: str | None = None,
                         provider_only: str | None = None,
                         allow_fallbacks: bool | None = None) -> dict:
    """Build OpenRouter's unified reasoning/provider payload.

    Provider pinning is opt-in. ``allow_fallbacks=False`` means OpenRouter must
    use one of the listed providers or fail, rather than silently routing to a
    different quantization/provider.
    """
    body: dict = {}
    effort = reasoning_effort if reasoning_effort is not None else settings.GENERATION_REASONING_EFFORT
    if effort:
        body["reasoning"] = {"effort": effort}
    only = provider_only if provider_only is not None else settings.OPENROUTER_PROVIDER_ONLY
    providers = [item.strip() for item in (only or "").split(",") if item.strip()]
    if providers:
        body["provider"] = {
            "only": providers,
            "allow_fallbacks": (settings.OPENROUTER_ALLOW_FALLBACKS
                                if allow_fallbacks is None else allow_fallbacks),
        }
    return body

def generate_completion(
    prompt: str,
    system_message: str = "You are a helpful assistant.",
    temperature: float | None = None,  # None -> settings.GENERATION_TEMPERATURE
    reasoning_effort: str | None = None,  # None -> settings.GENERATION_REASONING_EFFORT
    model: str | None = None,  # None -> settings.GENERATION_MODEL
    inherit_generation_settings: bool = True,
    max_retries: int = 3,
    #max_tokens: int = 1024,
) -> str:
    if not prompt or not prompt.strip():
        raise ValueError("Prompt must not be empty.")
    active_model = model or settings.GENERATION_MODEL
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": prompt}
    ]
    # Answer generation inherits the generation settings. Retrieval helpers
    # (e.g. Phase 2 query-entity extraction) explicitly set inherit=False so
    # changing the answer model cannot change retrieval.
    if inherit_generation_settings:
        if temperature is None:
            temperature = settings.GENERATION_TEMPERATURE
        temperature_kwargs = {} if temperature is None else {"temperature": temperature}
        reasoning_effort = reasoning_effort or settings.GENERATION_REASONING_EFFORT
    else:
        temperature_kwargs = {}
        reasoning_effort = None
    reasoning_kwargs = {}
    if reasoning_effort:
        if active_model.startswith("openrouter/"):
            reasoning_kwargs = {"extra_body": openrouter_extra_body(reasoning_effort)}
        else:
            reasoning_kwargs = {"extra_body": {"reasoning_effort": reasoning_effort}}
    elif active_model.startswith("openrouter/"):
        extra_body = openrouter_extra_body("")  # no inherited answer reasoning
        if extra_body:
            reasoning_kwargs = {"extra_body": extra_body}

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = completion(
                model=active_model,
                messages=messages,
                **temperature_kwargs,
                **reasoning_kwargs,
                #max_tokens=max_tokens,
                **llm_route(active_model),
            )
            content = response.choices[0].message.content
            if content is None:
                raise RuntimeError("LLM returned no content.")
            return content

        except AuthenticationError as e:
            raise RuntimeError(f"Invalid API key for model: {active_model}") from e
        except (RateLimitError, APIError) as e:
            last_exc = e
            if attempt >= max_retries:
                break
            backoff = 2 ** attempt  # 1s, 2s, 4s
            time.sleep(backoff)
            continue
        except Exception as e:
            # Non-retryable or unexpected — bubble up
            raise RuntimeError(f"LLM API error: {e}") from e

    # Exhausted retries
    if isinstance(last_exc, RateLimitError):
        raise RuntimeError("Rate limit hit — retries exhausted. Try again later or switch models.") from last_exc
    raise RuntimeError(f"LLM API error after {max_retries} retries: {last_exc}") from last_exc