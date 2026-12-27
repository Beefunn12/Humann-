"""plate_push: any photoreal plate with a depth-parallax, constant-speed log push. Used by every topic."""
from pydantic import BaseModel
from ..base import ShotPlugin
from ...core.plate import get_plate, load_depth, resolve_asset


class PlatePush(ShotPlugin):
    name = "plate_push"

    class Params(BaseModel):
        procedural: str = "tissue"  # test-plate kind when no plate asset is given

    def setup(self):
        if "plate" not in self.shot.assets:
            self.shot.assets["plate"] = f"procedural:{self.p.procedural}"
        self.plate = get_plate(self.shot, "plate", self.base_dir, self.size, self.seed)
        dp = resolve_asset(self.shot, "depth", self.base_dir)
        self._depth = load_depth(dp, self.plate)

    def depth(self):
        return self._depth

    def frame(self, t):
        return self.plate
