"""Read-only graph candidates; validation and persistence belong to later phases."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


ENTITY_TYPES = frozenset({"Scenario", "Problem", "Cause", "Strategy", "Experiment", "Outcome", "Experience"})
RELATION_TYPES = frozenset({"HAS_PROBLEM", "MAY_BE_CAUSED_BY", "ADDRESSES", "EVALUATED_IN",
                            "PRODUCED", "SUPPORTS", "APPLIES_TO", "DERIVED_FROM", "OBSERVED_IN"})


class _FrozenMapping(Mapping[str, object]):
    """A defensive, recursive snapshot that still supports dataclasses.asdict()."""

    __slots__ = ("_items",)

    def __init__(self, value: Mapping[str, object]) -> None:
        object.__setattr__(self, "_items", MappingProxyType({key: _freeze(item) for key, item in value.items()}))

    def __getitem__(self, key: str) -> object:
        return self._items[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("candidate mapping is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("candidate mapping is immutable")

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Mapping) and dict(self.items()) == dict(other.items())

    def __repr__(self) -> str:
        return f"_FrozenMapping({dict(self.items())!r})"

    def __deepcopy__(self, memo: dict) -> dict:
        # dataclasses.asdict() deepcopies non-dict mappings. Return ordinary
        # JSON-shaped data for the existing model-context serialization path.
        return {key: _plain(item) for key, item in self.items()}


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        return _FrozenMapping(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"candidate properties require JSON-compatible values: {type(value).__name__}")


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


@dataclass(frozen=True)
class CandidateEvidenceRef:
    source_type: str
    source_id: str


@dataclass(frozen=True)
class GraphEntityCandidate:
    local_id: str
    entity_type: str
    name: str
    description: str | None = None
    properties: Mapping[str, object] = field(default_factory=dict)
    evidence_refs: tuple[CandidateEvidenceRef, ...] = ()
    origin: str = "deterministic"
    anchor: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "properties", _FrozenMapping(self.properties))
        if self.anchor is not None:
            object.__setattr__(self, "anchor", _FrozenMapping(self.anchor))


@dataclass(frozen=True)
class GraphRelationCandidate:
    source_local_id: str
    target_local_id: str
    relation_type: str
    rationale: str
    evidence_refs: tuple[CandidateEvidenceRef, ...]


@dataclass(frozen=True)
class GraphExtractionResult:
    memory_id: str
    memory_version: int
    evidence_fingerprint: str
    entities: tuple[GraphEntityCandidate, ...]
    relations: tuple[GraphRelationCandidate, ...]
    input_tokens: int
    output_tokens: int | None = None
