from pydantic import BaseModel

class VerifiableClaim(BaseModel):
    claim: str            # la afirmación factual
    chunk_id: str         # ej. "smith2023quantum-p7-b3"
    page: int
    quote: str            # cita literal entre comillas
    reference: dict       # {authors, year, venue, doi}