from dataclasses import dataclass, field
from typing import Optional, List

from omegaconf import OmegaConf
import numpy as np
from dynfabrics.mpscenes.obstacles.collision_obstacle import CollisionObstacle, CollisionObstacleConfig, GeometryConfig


@dataclass
class BoxGeometryConfig(GeometryConfig):
    """Configuration dataclass for geometry.

    This configuration class holds information about pose (inheriting from GeometryConfig)
    and size of the box obstacle.

    Attributes:
    ------------

    size: list[float]
    """
    size: list[float] = field(default_factory=list[float])


@dataclass
class BoxObstacleConfig(CollisionObstacleConfig):
    """Configuration dataclass for box obstacle.

    This configuration class holds information about the position, size
    and randomization of a rectengular obstacle.

    Attributes:
    ------------

    geometry : BoxGeometryConfig : Geometry of the box
    low : BoxGeometryConfig : Lower limit for randomization
    high : BoxGeometryConfig : Upper limit for randomization
    """

    geometry: BoxGeometryConfig
    low: Optional[BoxGeometryConfig] = None
    high: Optional[BoxGeometryConfig] = None


class BoxObstacle(CollisionObstacle):
    _config: BoxObstacleConfig

    def __init__(self, **kwargs):
        if 'schema' not in kwargs:
            schema = OmegaConf.structured(BoxObstacleConfig)
            kwargs['schema'] = schema
        super().__init__(**kwargs)
        self.check_completeness()

    def size(self) -> List[float]:
        """Get size of box obstacle, length, width, height."""
        return self._config.geometry.size

    def limit_low(self):
        if self._config.low:
            return [
                np.array(self._config.low.position),
                self._config.low.size
            ]
        else:
            return [np.ones(self.dimension()) * -1, 0, 0, 0]

    def limit_high(self):
        if self._config.high:
            return [
                np.array(self._config.high.position),
                self._config.high.size
            ]
        else:
            return [np.ones(self.dimension()) * 1, 1, 1, 1]

    def shuffle(self) -> None:
        """
        Randomize the obstacle by shuffling the position, length, width and
        height.
        """
        self._config.geometry.position = np.random.uniform(
            self.limit_low()[0], self.limit_high()[0], self.dimension()
        ).tolist()
        self._config.geometry.size = np.random.uniform(
            self.limit_low()[1:4],
            self.limit_high()[1:4]
        ).tolist()

    def distance(self, point: np.ndarray, **kwargs) -> float:
        """
        Get distance between point and the box obstacleself.

        The point is transformed into the main axes of the obstacle. Then, the
        halfplanes are used to compute the distance.
        """
        pos = self.point_into_obstacle_frame(point, **kwargs)
        if True:
            half_size = 0.5 * np.asarray(self.size()).reshape(3, -1)
            q = np.abs(pos) - (half_size if pos.ndim > 1 else half_size.ravel())
            return np.linalg.norm(np.maximum(q, 0.0), axis=0) + np.minimum(np.max(q, axis=0), 0.0)
        else:
            q = np.transpose(np.subtract(np.transpose(np.absolute(pos)),
                                         np.array(self.size()) / 2.0))
            return np.linalg.norm(np.maximum(q, 0), axis=0) + np.minimum(np.maximum(q[0], np.maximum(q[1], q[2])), 0.0)
