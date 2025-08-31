import time
from typing import Optional

import rclpy
from rclpy.node import Node
import py_trees


# ============ Behaviours ============

class CheckBattery(py_trees.behaviour.Behaviour):
    """
    Lee un valor de batería desde la pizarra (blackboard).
    Si battery_level < threshold, marca 'battery_low' = True.
    """
    def __init__(self, name="CheckBattery", threshold: float = 20.0):
        super().__init__(name)
        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(key='battery_level', access=py_trees.common.Access.READ)
        self.blackboard.register_key(key='battery_low', access=py_trees.common.Access.WRITE)
        self.threshold = threshold

    def update(self):
        level = getattr(self.blackboard, 'battery_level', 100.0)
        self.blackboard.battery_low = level < self.threshold
        return py_trees.common.Status.SUCCESS


class GoCharge(py_trees.behaviour.Behaviour):
    """
    Simula ir a una estación de carga cuando la batería está baja.
    Retorna RUNNING por unas 't' iteraciones y luego SUCCESS.
    """
    def __init__(self, name="GoCharge", ticks_to_charge: int = 20):
        super().__init__(name)
        self.ticks_to_charge = ticks_to_charge
        self.counter = 0
        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(key='battery_level', access=py_trees.common.Access.WRITE)

    def initialise(self):
        self.counter = 0

    def update(self):
        if self.counter < self.ticks_to_charge:
            self.counter += 1
            # recarga lenta
            current = getattr(self.blackboard, 'battery_level', 10.0)
            self.blackboard.battery_level = min(100.0, current + 2.0)
            return py_trees.common.Status.RUNNING
        return py_trees.common.Status.SUCCESS


class HaveGoal(py_trees.behaviour.Behaviour):
    """
    Chequea si hay una meta disponible en la pizarra (goal pose, en este demo solo un flag).
    """
    def __init__(self, name="HaveGoal"):
        super().__init__(name)
        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(key='have_goal', access=py_trees.common.Access.READ)

    def update(self):
        return py_trees.common.Status.SUCCESS if getattr(self.blackboard, 'have_goal', False) else py_trees.common.Status.FAILURE


class MoveToGoal(py_trees.behaviour.Behaviour):
    """
    Simula moverse hacia una meta.
    En un robot real, aquí invocarías Nav2 o una Action de navegación.
    """
    def __init__(self, name="MoveToGoal", ticks_to_arrive: int = 30):
        super().__init__(name)
        self.ticks_to_arrive = ticks_to_arrive
        self.counter = 0
        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(key='have_goal', access=py_trees.common.Access.WRITE)

    def initialise(self):
        self.counter = 0

    def update(self):
        if self.counter < self.ticks_to_arrive:
            self.counter += 1
            return py_trees.common.Status.RUNNING
        # Llegó
        self.blackboard.have_goal = False
        return py_trees.common.Status.SUCCESS


class Wander(py_trees.behaviour.Behaviour):
    """
    Comportamiento por defecto: deambular.
    """
    def __init__(self, name="Wander"):
        super().__init__(name)

    def update(self):
        # aquí pondrías un control simple de patrulla o random walk
        return py_trees.common.Status.RUNNING


# ============ Nodo ROS2 que "tiquea" el BT ============

class BTNode(Node):
    def __init__(self):
        super().__init__('bt_node')

        # Blackboard inicial
        self.blackboard = py_trees.blackboard.Client(name="ROS2Main")
        self.blackboard.register_key(key='battery_level', access=py_trees.common.Access.WRITE)
        self.blackboard.register_key(key='battery_low', access=py_trees.common.Access.WRITE)
        self.blackboard.register_key(key='have_goal', access=py_trees.common.Access.WRITE)

        self.blackboard.battery_level = 50.0   # estado inicial
        self.blackboard.battery_low = False
        self.blackboard.have_goal = True       # hay meta al inicio para ver la transición

        # Construir el árbol
        self.tree = self.build_tree()

        # Timer para "tickear" el árbol a 10 Hz (cada 0.1 s)
        self.timer = self.create_timer(0.1, self.tick_tree)

        self.get_logger().info("BT listo. Publica logs en consola. Usa parámetros para simular.")

    def build_tree(self) -> py_trees.trees.BehaviourTree:
        # Rama 1: Si batería baja -> cargar
        check_battery = CheckBattery(threshold=20.0)
        go_charge = GoCharge(ticks_to_charge=20)
        need_charge = py_trees.composites.Sequence(name="HandleLowBattery", memory=False, children=[
            check_battery,
            py_trees.meta.success_is_running(GoCharge)() if False else go_charge
        ])

        # Rama 2: Si hay meta -> ir a meta
        have_goal = HaveGoal()
        move_to_goal = MoveToGoal(ticks_to_arrive=30)
        pursue_goal = py_trees.composites.Sequence(name="PursueGoal", memory=True, children=[
            have_goal,
            move_to_goal
        ])

        # Rama 3: Deambular
        wander = Wander()

        # Selector de alto nivel (prioriza cargar > ir a meta > deambular)
        root = py_trees.composites.Selector(name="TopSelector", memory=False, children=[
            # Sub-árbol de batería solo tiene éxito si necesita cargar y termina de cargar
            py_trees.composites.Sequence(name="IfLowBatteryThenCharge", memory=False, children=[
                check_battery,
                py_trees.decorators.SuccessIsFailure(
                    name="BatteryLow?",
                    child=py_trees.behaviours.CheckBlackboardVariableExists(
                        name="Dummy",  # no se usa, decorador invierte
                        variable_name="/unused"
                    )
                )
            ]),
            need_charge,   # intentará cargar si la verificación puso battery_low=True
            pursue_goal,
            wander
        ])

        # Nota: para simplificar, dejamos la lógica de selección “primero cargar, luego meta, luego deambular”.
        # En un proyecto real, usarías condiciones explícitas en ramas (por ej., un Behaviour que comprueba battery_low).
        tree = py_trees.trees.BehaviourTree(root)

        # Visualización en consola
        py_trees.logging.level = py_trees.logging.Level.INFO
        snapshot_visitor = py_trees.visitors.SnapshotVisitor()
        tree.add_visitor(snapshot_visitor)

        return tree

    def tick_tree(self):
        # Simulación: la batería va cayendo lentamente si no estamos cargando
        # (si GoCharge está RUNNING, la batería sube desde el propio comportamiento).
        # Para un robot real, sustituye esto por lecturas de topics/sensores.
        if not getattr(self.blackboard, 'battery_low', False):
            self.blackboard.battery_level = max(0.0, self.blackboard.battery_level - 0.2)

        self.tree.tick()

        # Logging rápido
        self.get_logger().info(
            f"battery={self.blackboard.battery_level:.1f}%, "
            f"battery_low={self.blackboard.battery_low}, "
            f"have_goal={self.blackboard.have_goal}"
        )


def main(args: Optional[list] = None):
    rclpy.init(args=args)
    node = BTNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
