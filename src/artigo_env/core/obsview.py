"""Read-only view of an observation and the context given to curve services (SDD 10 §2, DEC-072).

``ObsView`` is built from the observation dictionary of ``ArtigoCoreEnv`` plus the allow-listed
``info`` keys ``screen`` and ``title_progress``; nothing else leaves the environment, so a service
or reward term that only sees an ``ObsView`` cannot reach hidden text. This module lives in
``core`` so services and wrappers use it without importing ``envs`` or ``engine``.

Observation codes (see ``envs/observation.py``): ``-3`` padding, ``-2`` hidden, ``-1`` visible but
outside the vocabulary, ``0..|V|-1`` a lemma of V, ``|V|+i`` a stopword. The flag bits are mirrored
below because ``core`` cannot import ``envs``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from artigo_env.core.vocab import Vocabulary

PAD = -3
HIDDEN = -2
OUTSIDE = -1

FLAG_HEADER = 1 << 0
FLAG_PARAGRAPH_BREAK = 1 << 1
FLAG_PARTIAL = 1 << 2
FLAG_STOPWORD = 1 << 3
FLAG_VISIBLE = 1 << 4
FLAG_PARENTHESES = 1 << 5

_ARRAY_KEYS = (
    "body_lemma",
    "body_form",
    "body_length",
    "body_flags",
    "title_lemma",
    "title_form",
    "title_length",
    "title_flags",
    "history",
)


def _frozen(array: Any) -> npt.NDArray[Any]:
    view = np.asarray(array).view()
    view.flags.writeable = False
    return view


@dataclass(frozen=True, eq=False)
class ObsView:
    """Read-only arrays of one observation (padded to the fixed observation size)."""

    body_lemma: npt.NDArray[np.int32]
    body_form: npt.NDArray[np.int32]
    body_length: npt.NDArray[np.int16]
    body_flags: npt.NDArray[np.uint8]
    title_lemma: npt.NDArray[np.int32]
    title_form: npt.NDArray[np.int32]
    title_length: npt.NDArray[np.int16]
    title_flags: npt.NDArray[np.uint8]
    history: npt.NDArray[np.int32]  # rows (action, count, outcome code); unused rows are -1
    n_body: int
    n_title: int
    step: int
    screen: Mapping[str, Any] = field(default_factory=dict)
    title_progress: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_obs(cls, obs: Mapping[str, Any], info: Mapping[str, Any] | None = None) -> ObsView:
        info = info or {}
        n_body, n_title = (int(x) for x in np.asarray(obs["n_tokens"]).tolist())
        arrays = {key: _frozen(obs[key]) for key in _ARRAY_KEYS}
        return cls(
            **arrays,
            n_body=n_body,
            n_title=n_title,
            step=int(np.asarray(obs["step"]).reshape(-1)[0]),
            screen=info.get("screen", {}),
            title_progress=info.get("title_progress", {}),
        )

    # -- screen-derived helpers (flags only, so no vocabulary is needed) -----------------------

    def body_revealed_content(self) -> npt.NDArray[np.bool_]:
        """Per body token: visible and not a stopword (``(L,)``, padding is ``False``)."""
        f = self.body_flags
        mask: npt.NDArray[np.bool_] = ((f & FLAG_VISIBLE) != 0) & ((f & FLAG_STOPWORD) == 0)
        return mask

    def body_content_counts(self) -> tuple[int, int]:
        """``(revealed, total)`` content tokens of the body (hidden tokens count as content)."""
        n = self.n_body
        f = self.body_flags[:n]
        total = int(np.count_nonzero((f & FLAG_STOPWORD) == 0))
        revealed = int(np.count_nonzero(self.body_revealed_content()[:n]))
        return revealed, total

    def title_content_counts(self) -> tuple[int, int]:
        """``(revealed, total)`` non-stopword tokens of the title."""
        n = self.n_title
        f = self.title_flags[:n]
        content = (f & FLAG_STOPWORD) == 0
        revealed = content & ((f & FLAG_VISIBLE) != 0)
        return int(np.count_nonzero(revealed)), int(np.count_nonzero(content))


@dataclass(frozen=True)
class ServiceContext:
    """Static configuration given to every service (SDD 10 §2)."""

    vocab: Vocabulary
    knowledge: Any | None = None  # KnowledgeStore | None (typed Any: core cannot import services)
    knowledge_dir: Path | None = None
    lengths_visible: str = "all"  # "all" | "title_only" | "none"
    t_max: int = 400
