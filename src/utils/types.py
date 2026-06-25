from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Citation:
    doc: str
    location: str
    chunk_id: Optional[str] = None
    extractor: Optional[str] = None
    confidence: Optional[float] = None


@dataclass
class AgentResult:
    answer: str
    citations: List[Citation]
    refused: bool = False
    refusal_reason: Optional[str] = None
