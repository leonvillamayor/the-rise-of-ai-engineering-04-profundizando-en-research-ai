"""
Episodio 4 · Patrón 3: citación verificable como contrato, no como prompt.

Idea central: una cita no es un string pegado al final de la respuesta.
Es un objeto con metadatos de procedencia (chunk_id, hash, quote literal)
que el sistema verifica contra un registro de fuentes. Si la cita no
verifica, el contrato se rompe: no se publica.
"""
from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# 1. Chunk: la unidad atómica de retrieval (viene del episodio anterior).
# ---------------------------------------------------------------------------
class Chunk(BaseModel):
    chunk_id: str
    document_id: str
    page: int
    offset_start: int
    offset_end: int
    content: str
    content_hash: str

    @staticmethod
    def compute_hash(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def create(
        cls,
        document_id: str,
        page: int,
        content: str,
        offset_start: int = 0,
    ) -> "Chunk":
        content_hash = cls.compute_hash(content)
        chunk_id = f"{document_id}:p{page}:o{offset_start}:{content_hash}"
        return cls(
            chunk_id=chunk_id,
            document_id=document_id,
            page=page,
            offset_start=offset_start,
            offset_end=offset_start + len(content),
            content=content,
            content_hash=content_hash,
        )


# ---------------------------------------------------------------------------
# 2. Citation: el objeto-contrato. No es un string, es un tipo validado.
# ---------------------------------------------------------------------------
class Citation(BaseModel):
    """Una cita como contrato: viaja con su prueba criptográfica."""

    claim: str = Field(..., description="Afirmación atómica que sustenta esta cita")
    chunk_id: str = Field(..., description="Identificador del chunk fuente")
    exact_quote: str = Field(..., description="Substring literal extraído del chunk")
    quote_hash: str = Field(..., description="SHA-256 del quote para detectar manipulación")
    citation_kind: Literal["direct", "paraphrase", "figure_ref"] = "direct"

    @field_validator("quote_hash")
    @classmethod
    def quote_hash_matches_quote(cls, v: str, info) -> str:
        quote = info.data.get("exact_quote", "")
        expected = Chunk.compute_hash(quote)
        if v != expected:
            raise ValueError(
                f"quote_hash no coincide: esperado {expected}, recibido {v}"
            )
        return v


# ---------------------------------------------------------------------------
# 3. CitationRegistry: la fuente de verdad. Separa almacenamiento de claim.
# ---------------------------------------------------------------------------
class CitationRegistry:
    """Registro inmutable de chunks. Cualquier cita se verifica contra él."""

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}

    def register(self, chunk: Chunk) -> None:
        self._chunks[chunk.chunk_id] = chunk

    def verify(self, citation: Citation) -> tuple[bool, str]:
        """Devuelve (ok, motivo). El motivo explica por qué falla."""
        chunk = self._chunks.get(citation.chunk_id)
        if chunk is None:
            return False, f"chunk_id {citation.chunk_id} no registrado"
        if citation.quote_hash != Chunk.compute_hash(citation.exact_quote):
            return False, "quote_hash manipulado o inconsistente"
        if citation.exact_quote not in chunk.content:
            return False, "exact_quote no aparece en el contenido del chunk"
        return True, "ok"


# ---------------------------------------------------------------------------
# 4. VerifiableAnswer: respuesta donde claim y citation viajan juntos.
# ---------------------------------------------------------------------------
class VerifiableAnswer(BaseModel):
    question: str
    claims: list[tuple[str, Citation]] = Field(
        default_factory=list,
        description="Lista de (afirmación, citation). Inseparables.",
    )

    @model_validator(mode="after")
    def at_least_one_claim(self) -> "VerifiableAnswer":
        if not self.claims:
            raise ValueError("Una respuesta verificable requiere >=1 claim")
        return self

    def audit(self, registry: CitationRegistry) -> list[dict[str, object]]:
        """Auditoría: cada claim debe pasar el contrato contra el registro."""
        report: list[dict[str, object]] = []
        for claim_text, citation in self.claims:
            ok, reason = registry.verify(citation)
            report.append(
                {
                    "claim": claim_text,
                    "chunk_id": citation.chunk_id,
                    "quote": citation.exact_quote,
                    "verified": ok,
                    "reason": reason,
                }
            )
        return report


# ---------------------------------------------------------------------------
# 5. Demostración: el contrato detecta citas inventadas.
# ---------------------------------------------------------------------------
def demo() -> None:
    # Corpus: dos chunks extraídos de papers (chunking semántico del ep. anterior)
    chunk_a = Chunk.create(
        document_id="arxiv:2402.04617",
        page=3,
        content=(
            "RAG reduces hallucination by grounding generation in retrieved "
            "evidence. However, retrieval quality is the bottleneck."
        ),
        offset_start=1200,
    )
    chunk_b = Chunk.create(
        document_id="arxiv:2310.04707",
        page=7,
        content=(
            "Citation faithfulness requires that every generated claim be "
            "traceable to a specific source span with a verifiable quote."
        ),
        offset_start=3400,
    )

    registry = CitationRegistry()
    registry.register(chunk_a)
    registry.register(chunk_b)

    # Citas reales: el quote existe literalmente en el chunk registrado.
    quote_a = (
        "RAG reduces hallucination by grounding generation in retrieved evidence."
    )
    cit_a = Citation(
        claim="RAG reduce la alucinación fundamentando la generación en evidencia.",
        chunk_id=chunk_a.chunk_id,
        exact_quote=quote_a,
        quote_hash=Chunk.compute_hash(quote_a),
    )

    quote_b = (
        "Citation faithfulness requires that every generated claim be "
        "traceable to a specific source span with a verifiable quote."
    )
    cit_b = Citation(
        claim="La fidelidad de citación exige trazabilidad al span fuente.",
        chunk_id=chunk_b.chunk_id,
        exact_quote=quote_b,
        quote_hash=Chunk.compute_hash(quote_b),
    )

    answer = VerifiableAnswer(
        question="¿Ayuda RAG con la alucinación?",
        claims=[
            ("RAG reduce alucinación al fundamentar la generación.", cit_a),
            ("La fidelidad de citación exige trazabilidad al span.", cit_b),
        ],
    )

    print("=== Auditoría de la respuesta ===")
    for row in answer.audit(registry):
        print(row)

    # Cita inventada: el quote NO existe en ningún chunk registrado.
    fake_quote = "Model X outperforms GPT-4 on every benchmark ever proposed."
    fake_cit = Citation(
        claim="El modelo X supera a GPT-4 en todos los benchmarks.",
        chunk_id=chunk_a.chunk_id,  # intenta colgarse de un chunk real
        exact_quote=fake_quote,
        quote_hash=Chunk.compute_hash(fake_quote),
    )
    ok, reason = registry.verify(fake_cit)
    print("\n=== Cita inventada ===")
    print({"verified": ok, "reason": reason})


if __name__ == "__main__":
    demo()