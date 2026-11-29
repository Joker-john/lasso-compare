from .admm import admm
from .coordinate_descent import coordinate_descent
from .fista import fista
from .ista import ista

SOLVERS = {
    "ISTA": ista,
    "FISTA": fista,
    "ADMM": admm,
    "Coordinate Descent": coordinate_descent,
}
