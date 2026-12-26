"""A folder that falls back on earlier runs.

New files always go to the first place. Reads take the first place that has the file,
so one step can be repeated on top of a finished run without copies or links.
"""

from dataclasses import dataclass, field
from pathlib import Path


class Folder:
    def __init__(self, new, *earlier):
        self.places = (Path(new), *(Path(p) for p in earlier))

    def __truediv__(self, name):
        """Path to read. A file that exists nowhere resolves to the first place."""
        return next((p / name for p in self.places if (p / name).exists()), self.places[0] / name)

    def sub(self, name):
        return Folder(*(p / name for p in self.places))

    def new(self, name):
        """Path to write."""
        path = self.places[0] / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def glob(self, pattern):
        """Matches of all places, sorted by name. Earlier places win."""
        found = {}
        for place in self.places:
            for path in place.glob(pattern):
                found.setdefault(path.name, path)
        return [found[name] for name in sorted(found)]


@dataclass(frozen=True)
class Work:
    """Paths of one run. `names` maps a folder of the run to its place in the saved one."""

    data: Path  # Target folder with the downloaded files. Never written.
    root: Path
    saved: Path | None = None
    names: dict = field(default_factory=dict)

    def at(self, name):
        old = [self.saved / self.names[name]] if self.saved and name in self.names else []
        return Folder(self.root / name, *old)
