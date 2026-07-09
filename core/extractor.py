"""
Structured information extraction from transcripts using a local Ollama LLM.
Extracts: summary, action items, named entities, key topics, sentiment.
Gracefully disabled if extraction is turned off or the Ollama server is unreachable.
"""
import json
from dataclasses import dataclass, field

import httpx
import ollama

from config import settings
from utils.logging_config import get_logger

log = get_logger(__name__)

EXTRACTION_PROMPT = """You are an AI assistant that extracts structured information from audio transcripts.

Given the following transcript, extract:
1. summary: 2-3 sentence summary of what was discussed
2. action_items: list of concrete tasks or next steps mentioned (empty list if none)
3. entities: named entities (people, organizations, places, products) as {name, type} objects
4. key_topics: 3-5 main topics discussed
5. sentiment: overall sentiment of the conversation (positive/neutral/negative)

Respond ONLY with valid JSON matching this exact schema:
{
  "summary": "string",
  "action_items": ["string"],
  "entities": [{"name": "string", "type": "PERSON|ORG|PLACE|PRODUCT|OTHER"}],
  "key_topics": ["string"],
  "sentiment": "positive|neutral|negative"
}

TRANSCRIPT:
{transcript}"""


@dataclass
class ExtractionResult:
    summary: str = ""
    action_items: list[str] = field(default_factory=list)
    entities: list[dict] = field(default_factory=list)
    key_topics: list[str] = field(default_factory=list)
    sentiment: str = "neutral"
    extraction_enabled: bool = True


class Extractor:
    """
    Uses a local Ollama LLM to extract structured data from a transcript string.
    Returns a null result (extraction_enabled=False) if extraction is disabled
    or the Ollama server cannot be reached.
    """

    def __init__(self):
        self._client: ollama.Client | None = None

    def _load(self):
        if self._client is None:
            self._client = ollama.Client(host=settings.ollama_base_url)

    def extract(self, transcript_text: str) -> ExtractionResult:
        """
        Run structured extraction on a full transcript string.
        If extraction is disabled or Ollama is unreachable, returns a disabled
        result with empty fields so the pipeline degrades gracefully.
        """
        if not settings.extraction_enabled:
            log.debug("Extraction skipped — extraction disabled")
            return ExtractionResult(extraction_enabled=False)

        self._load()

        if not transcript_text.strip():
            return ExtractionResult(summary="[Empty transcript]")

        # Use replace(), not .format() — the prompt contains literal JSON braces
        # that str.format() would misread as placeholders.
        prompt = EXTRACTION_PROMPT.replace("{transcript}", transcript_text[:8000])  # token safety

        try:
            response = self._client.chat(
                model=settings.extraction_model,
                messages=[{"role": "user", "content": prompt}],
                format="json",  # constrain output to valid JSON
                options={"temperature": 0, "num_predict": 1024},
            )

            raw = response["message"]["content"].strip()

            # Strip markdown fences if the model wraps output despite JSON mode
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            raw = raw.strip()

            data = json.loads(raw)

            return ExtractionResult(
                summary=data.get("summary", ""),
                action_items=data.get("action_items", []),
                entities=data.get("entities", []),
                key_topics=data.get("key_topics", []),
                sentiment=data.get("sentiment", "neutral"),
                extraction_enabled=True,
            )

        except json.JSONDecodeError as e:
            log.error("Failed to parse extraction JSON", error=str(e), raw=raw[:200])
            return ExtractionResult(summary="[Extraction parse error]", extraction_enabled=True)

        except ollama.ResponseError as e:
            # Model missing / server error — e.g. model not pulled
            log.error("Ollama response error during extraction", error=str(e))
            return ExtractionResult(summary="[Extraction model error]", extraction_enabled=True)

        except (httpx.HTTPError, ConnectionError) as e:
            # Ollama server not running / unreachable — degrade gracefully
            log.warning("Ollama server unreachable — extraction disabled", error=str(e))
            return ExtractionResult(extraction_enabled=False)

    @property
    def is_available(self) -> bool:
        return settings.extraction_enabled
