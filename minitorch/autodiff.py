from dataclasses import dataclass
from typing import Any, Iterable, List, Tuple

from typing_extensions import Protocol

# ## Task 1.1
# Central Difference calculation


def central_difference(f: Any, *vals: Any, arg: int = 0, epsilon: float = 1e-6) -> Any:
    r"""
    Computes an approximation to the derivative of `f` with respect to one arg.

    See :doc:`derivative` or https://en.wikipedia.org/wiki/Finite_difference for more details.

    Args:
        f : arbitrary function from n-scalar args to one value
        *vals : n-float values $x_0 \ldots x_{n-1}$
        arg : the number $i$ of the arg to compute the derivative
        epsilon : a small constant

    Returns:
        An approximation of $f'_i(x_0, \ldots, x_{n-1})$
    """
    vals_posdidf = [val if i!= arg else val+epsilon for i, val in enumerate(vals)]
    vals_negdif = [val if i!= arg else val-epsilon for i, val in enumerate(vals)]
    return (f(*vals_posdidf) - f(*vals_negdif))/(2*epsilon)


variable_count = 1


class Variable(Protocol):
    def accumulate_derivative(self, x: Any) -> None:
        pass

    @property
    def unique_id(self) -> int:
        pass

    def is_leaf(self) -> bool:
        pass

    def is_constant(self) -> bool:
        pass

    @property
    def parents(self) -> Iterable["Variable"]:
        pass

    def chain_rule(self, d_output: Any) -> Iterable[Tuple["Variable", Any]]:
        pass


def topological_sort(variable: Variable) -> Iterable[Variable]:
    """
    Computes the topological order of the computation graph.

    Args:
        variable: The right-most variable

    Returns:
        Non-constant Variables in topological order starting from the right.
    """
    topo_order = []
    mark = {}

    def visit(var: Variable):
        v_id = var.unique_id
        if mark.get(v_id, None) == 'permanent':
            return
        elif mark.get(v_id, None) == 'temporary':
            raise Exception("Computational Graph cannot have cycles for backprop to work")

        mark[v_id] = 'temporary'

        if not var.is_leaf() and not var.is_constant():
            for p in var.parents:
                visit(p)

        mark[v_id] = 'permanent'

        topo_order.append(var)

    visit(variable)

    topo_order.reverse()

    return topo_order


def backpropagate(variable: Variable, deriv: Any) -> None:
    """
    Runs backpropagation on the computation graph in order to
    compute derivatives for the leave nodes.

    Args:
        variable: The right-most variable
        deriv  : Its derivative that we want to propagate backward to the leaves.

    No return. Should write to its results to the derivative values of each leaf through `accumulate_derivative`.
    """

    topological_order = topological_sort(variable)

    derivatives = {}

    derivatives[variable.unique_id] = deriv

    for var in topological_order:
        v_id = var.unique_id

        dvar = derivatives.get(v_id, 0)

        if var.is_leaf():
            var.accumulate_derivative(dvar)
            continue

        if not var.is_constant():
            pairs = var.chain_rule(dvar)
            for parent, dparent in pairs:
                p_id = parent.unique_id
                derivatives[p_id] = derivatives.get(p_id, 0) + dparent


@dataclass
class Context:
    """
    Context class is used by `Function` to store information during the forward pass.
    """

    no_grad: bool = False
    saved_values: Tuple[Any, ...] = ()

    def save_for_backward(self, *values: Any) -> None:
        "Store the given `values` if they need to be used during backpropagation."
        if self.no_grad:
            return
        self.saved_values = values

    @property
    def saved_tensors(self) -> Tuple[Any, ...]:
        return self.saved_values
