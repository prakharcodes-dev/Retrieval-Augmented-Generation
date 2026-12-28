"""Backward-compatible imports for the canonical answer generator module."""

from app.generation.answer_generator import AnswerGenerator, CitedAnswer, RAGGenerator

__all__ = ["AnswerGenerator", "CitedAnswer", "RAGGenerator"]
