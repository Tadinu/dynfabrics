## TYPE --
##
import mujoco as mj

MJ_GEOM_TYPES: dict[mj.mjtGeom, str] = {
    mj.mjtGeom.mjGEOM_MESH: 'mesh',
    mj.mjtGeom.mjGEOM_BOX: 'box',
    mj.mjtGeom.mjGEOM_SPHERE: 'sphere',
    mj.mjtGeom.mjGEOM_CYLINDER: 'cylinder',
    mj.mjtGeom.mjGEOM_CAPSULE: 'capsule',
    mj.mjtGeom.mjGEOM_ELLIPSOID: 'ellipsoid'
}
