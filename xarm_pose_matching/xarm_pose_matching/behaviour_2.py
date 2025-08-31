import rclpy
from rclpy.node import Node
import py_trees
import cv2
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

# ==== Behaviour: Detecta objetos con YOLO ====
class DetectObjectsYOLO(py_trees.behaviour.Behaviour):
    def __init__(self, name="DetectYOLO"):
        super().__init__(name)
        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(key="detections", access=py_trees.common.Access.WRITE)
        self.bridge = CvBridge()
        self.last_image = None

    def update(self):
        if self.last_image is None:
            return py_trees.common.Status.FAILURE

        # Aquí deberías cargar tu modelo YOLO (ej: ultralytics.YOLO("yolov8n.pt"))
        # y hacer la inferencia sobre self.last_image
        results = []  # <- lista simulada de detecciones [ {bbox, conf, cls}, ... ]

        if len(results) == 0:
            return py_trees.common.Status.FAILURE

        self.blackboard.detections = results
        return py_trees.common.Status.SUCCESS

    def set_image(self, msg: Image):
        self.last_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")


# ==== Behaviour: Selecciona el objeto más grande ====
class SelectLargestObject(py_trees.behaviour.Behaviour):
    def __init__(self, name="SelectLargest"):
        super().__init__(name)
        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(key="detections", access=py_trees.common.Access.READ)
        self.blackboard.register_key(key="selected", access=py_trees.common.Access.WRITE)

    def update(self):
        detections = getattr(self.blackboard, "detections", [])
        if not detections:
            return py_trees.common.Status.FAILURE

        # Selección del bbox más grande
        largest = max(detections, key=lambda d: d["bbox"][2] * d["bbox"][3])
        self.blackboard.selected = largest
        return py_trees.common.Status.SUCCESS


# ==== Behaviour: Segmentación del objeto seleccionado ====
class SegmentSelectedObject(py_trees.behaviour.Behaviour):
    def __init__(self, name="SegmentObject"):
        super().__init__(name)
        self.blackboard = self.attach_blackboard_client(name=name)
        self.blackboard.register_key(key="selected", access=py_trees.common.Access.READ)
        self.blackboard.register_key(key="mask", access=py_trees.common.Access.WRITE)

    def update(self):
        selected = getattr(self.blackboard, "selected", None)
        if selected is None:
            return py_trees.common.Status.FAILURE

        # Aquí llamas tu modelo de segmentación con el bbox/id
        mask = None  # <- simulación de máscara binaria
        self.blackboard.mask = mask
        return py_trees.common.Status.SUCCESS


# ==== Nodo ROS2 que conecta cámara y BT ====
class VisionBTNode(Node):
    def __init__(self):
        super().__init__('vision_bt_node')
        self.detector = DetectObjectsYOLO()
        self.tree = self.build_tree()

        self.sub = self.create_subscription(Image, "/camera/image_raw", self.image_cb, 10)
        self.timer = self.create_timer(0.1, self.tick_tree)

    def image_cb(self, msg: Image):
        self.detector.set_image(msg)

    def build_tree(self):
        seq = py_trees.composites.Sequence(name="DetectAndSegment", children=[
            self.detector,
            SelectLargestObject(),
            SegmentSelectedObject()
        ])
        idle = py_trees.behaviours.Running(name="Idle")
        root = py_trees.composites.Selector(name="VisionPipeline", children=[seq, idle])
        return py_trees.trees.BehaviourTree(root)

    def tick_tree(self):
        self.tree.tick()


def main(args=None):
    rclpy.init(args=args)
    node = VisionBTNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
