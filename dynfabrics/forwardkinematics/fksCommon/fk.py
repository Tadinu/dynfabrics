from typing import Union
import numpy as np
import casadi as ca


class ForwardKinematics():
    """Abstract class for forward kinematics"""

    _n: int
    _desc: str
    _root_link: str
    _end_links: list[str]

    def __init__(self):
        self._base_transform_ca = ca.SX.sym("base_transform", 4, 4)

    def set_base_transform_ca(self, base_transform: ca.SX):
        self._base_transform_ca = base_transform

    def n(self) -> int:
        return self._n

    @property
    def root_link(self) -> str:
        return self._root_link

    @property
    def end_links(self) -> list[str]:
        return self._end_links
    
    def casadi(self, q: ca.SX,
               child_link: Union[int, str],
               parent_link: Union[int, str, None] = None,
               base_transform: ca.SX = ca.SX.eye(4),
               link_transformation=np.eye(4),
               position_only: bool = False) -> ca.SX:
        raise NotImplementedError

    def numpy(self, q: np.ndarray,
              child_link: Union[int, str],
              parent_link: Union[int, str, None] = None,
              base_transform: np.ndarray = np.identity(4),
              link_transformation=np.eye(4),
              position_only: bool = False) -> np.ndarray:
        raise NotImplementedError
