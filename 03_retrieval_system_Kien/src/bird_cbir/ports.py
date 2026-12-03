"""Ports shared by the scoring core and adapters."""
from typing import Protocol

from .models import DecodedImage, FeatureSpec, GallerySnapshot, Problem, QueryFeatures, QueryInput


class FeatureExtractor(Protocol):
    def extract(self, query: QueryInput, spec: FeatureSpec) -> QueryFeatures | Problem: ...


class FeatureRepository(Protocol):
    def open_snapshot(self, expected_version: str) -> GallerySnapshot | Problem: ...


class ImageDecoder(Protocol):
    def decode(self, payload: bytes) -> DecodedImage | Problem: ...
