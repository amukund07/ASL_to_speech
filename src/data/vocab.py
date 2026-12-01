from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path


def gloss_to_spoken(gloss: str) -> str:
    """Strip trailing variant digits from a gloss (e.g., KNIGHT1 -> KNIGHT)."""
    return re.sub(r"\d+$", "", gloss.strip())


@dataclass
class Vocab:
    """Mapping between ASL glosses, class indices, and spoken words."""

    gloss_to_id: dict[str, int]
    id_to_gloss: list[str]
    gloss_to_spoken: dict[str, str]

    @classmethod
    def from_words_file(cls, path: str | Path) -> Vocab:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        glosses = [line.strip() for line in lines if line.strip()]
        seen: set[str] = set()
        unique_glosses: list[str] = []
        for g in glosses:
            if g not in seen:
                seen.add(g)
                unique_glosses.append(g)

        g2id = {g: idx for idx, g in enumerate(unique_glosses)}
        g2spoken = {g: gloss_to_spoken(g) for g in unique_glosses}
        return cls(
            gloss_to_id=g2id,
            id_to_gloss=unique_glosses,
            gloss_to_spoken=g2spoken,
        )

    @property
    def num_classes(self) -> int:
        return len(self.id_to_gloss)

    def __len__(self) -> int:
        return self.num_classes

    def __contains__(self, gloss: str) -> bool:
        return gloss in self.gloss_to_id

    def encode(self, gloss: str) -> int:
        return self.gloss_to_id[gloss]

    def decode(self, class_id: int) -> str:
        return self.id_to_gloss[class_id]

    def spoken(self, gloss_or_id: str | int) -> str:
        gloss = self.decode(gloss_or_id) if isinstance(gloss_or_id, int) else gloss_or_id
        return self.gloss_to_spoken[gloss]

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "id_to_gloss": self.id_to_gloss,
            "gloss_to_spoken": self.gloss_to_spoken,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Vocab:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        id_to_gloss: list[str] = payload["id_to_gloss"]
        return cls(
            gloss_to_id={g: idx for idx, g in enumerate(id_to_gloss)},
            id_to_gloss=id_to_gloss,
            gloss_to_spoken=payload["gloss_to_spoken"],
        )
