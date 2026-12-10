"""Compose multiple experiments with shared parameters and local nuisance parameters."""
from dataclasses import dataclass
from .blocks import Block
from .model import Model
from .parameter_map import ParameterMap
from .settings import Settings
from .solve import solve


@dataclass(frozen=True, slots=True)
class Experiment:
    name: str
    model: Model
    coordinates: ParameterMap

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or '/' in self.name:
            raise ValueError('experiment names must be nonempty and cannot contain a slash')

    def local_point(self, point):
        return self.model.bounds.clip(self.coordinates.local(point))

    def mapped_block(self, block):
        def residual(point):
            return block.residual(self.local_point(point))

        def jacobian(point):
            data = block.jacobian(self.local_point(point))
            return tuple(self.coordinates.pullback(row) for row in data)

        return Block(f'{self.name}/{block.name}', block.size, residual,
                     jacobian if block.jacobian is not None else None, block.sigma, block.loss)


@dataclass(frozen=True, slots=True)
class JointFit:
    shared: object
    experiments: tuple[tuple[str, tuple[float, ...]], ...]


class JointCalibration:
    def __init__(self, experiments, bounds, scales=None, anchors=()):
        self.experiments = tuple(experiments)
        names = {experiment.name for experiment in self.experiments}
        if not names or len(names) != len(self.experiments):
            raise ValueError('expected uniquely named experiments')
        blocks = []
        for experiment in self.experiments:
            experiment.coordinates.validate_box(bounds, experiment.model.bounds)
            blocks.extend(experiment.mapped_block(block) for block in experiment.model.blocks)
        self.anchors = tuple(anchors)
        blocks.extend(self.anchors)
        self.model = Model(tuple(blocks), bounds, scales)

    def fit(self, initial, settings=Settings()):
        shared = solve(self.model, initial, settings)
        estimates = tuple((experiment.name, experiment.local_point(shared.point))
                          for experiment in self.experiments)
        return JointFit(shared, estimates)

    def without(self, names):
        names = frozenset(names)
        membership = {experiment.name for experiment in self.experiments}
        if not names <= membership:
            raise ValueError('cannot remove an unknown experiment')
        retained = tuple(experiment for experiment in self.experiments if experiment.name not in names)
        return JointCalibration(retained, self.model.bounds, self.model.scales, self.anchors)
