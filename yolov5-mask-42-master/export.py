# YOLOv5 模型权重转换为 ONNX 格式的代码
import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.mobile_optimizer import optimize_for_mobile

# 添加 YOLOv5 模型路径
FILE = Path(__file__).absolute()
sys.path.append(FILE.parents[0].as_posix())  # 添加 yolov5/ 到路径

# 导入 YOLOv5 相关模块
from models.common import Conv
from models.yolo import Detect
from models.experimental import attempt_load
from utils.activations import Hardswish, SiLU
from utils.general import colorstr, check_img_size, check_requirements, file_size, set_logging
from utils.torch_utils import select_device


def export_onnx(model, img, file, opset, train, dynamic, simplify):
    """
    将 PyTorch 模型导出为 ONNX 格式
    """
    prefix = colorstr("ONNX:")
    try:
        # 检查依赖
        check_requirements(("onnx", "onnx-simplifier"))
        import onnx
        import onnxsim

        print(f"\n{prefix} 开始导出，使用 ONNX {onnx.__version__}...")
        f = file.with_suffix(".onnx")  # 输出文件路径

        # 导出 ONNX 模型
        torch.onnx.export(
            model,
            img,
            f,
            verbose=False,
            opset_version=opset,
            training=torch.onnx.TrainingMode.TRAINING if train else torch.onnx.TrainingMode.EVAL,
            do_constant_folding=not train,
            input_names=["images"],
            output_names=["output"],
            dynamic_axes={
                "images": {0: "batch", 2: "height", 3: "width"},  # 动态输入形状
                "output": {0: "batch", 1: "anchors"},  # 动态输出形状
            } if dynamic else None
        )

        # 加载并验证 ONNX 模型
        model_onnx = onnx.load(f)
        onnx.checker.check_model(model_onnx)

        # 简化 ONNX 模型
        if simplify:
            print(f"{prefix} 使用 onnx-simplifier {onnxsim.__version__} 进行模型简化...")
            model_onnx, check = onnxsim.simplify(
                model_onnx,
                dynamic_input_shape=dynamic,
                input_shapes={"images": list(img.shape)} if dynamic else None
            )
            assert check, "模型简化失败！"

        # 保存简化后的模型
        onnx.save(model_onnx, f)
        print(f"{prefix} 导出成功，保存为 {f} ({file_size(f):.1f} MB)")
        print(f"{prefix} 可以使用 detect.py 进行推理测试: 'python detect.py --weights {f}'")
    except Exception as e:
        print(f"{prefix} 导出失败: {e}")


def run(weights="./best.pt", img_size=(640, 640), batch_size=1, device="cpu", opset=12, train=False, dynamic=False, simplify=True):
    """
    主函数：加载模型并导出为 ONNX 格式
    """
    t = time.time()
    file = Path(weights)  # 权重文件路径

    # 加载 PyTorch 模型
    device = select_device(device)  # 选择设备
    model = attempt_load(weights, map_location=device)  # 加载模型
    names = model.names  # 类别名称

    # 获取模型的最大步长
    stride = int(max(model.stride))  # 获取最大步长

    # 准备输入数据
    img_size = check_img_size(img_size, s=stride)  # 检查图像尺寸
    img = torch.zeros(batch_size, 3, *img_size).to(device)  # 创建虚拟输入

    # 设置模型为推理模式
    model.train() if train else model.eval()

    # 导出 ONNX 模型
    export_onnx(model, img, file, opset, train, dynamic, simplify)

    print(f"\n导出完成 ({time.time() - t:.2f}s)")
    print(f"结果保存到 {file.parent.resolve()}")
    print("可以使用 Netron 查看模型: https://netron.app")

def parse_opt():
    """
    解析命令行参数
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="./yolov5s.pt", help="权重文件路径")
    parser.add_argument("--img-size", nargs="+", type=int, default=[640, 640], help="图像尺寸 (高度, 宽度)")
    parser.add_argument("--batch-size", type=int, default=1, help="批量大小")
    parser.add_argument("--device", default="cpu", help="设备 (cuda 或 cpu)")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset 版本")
    parser.add_argument("--train", action="store_true", help="是否以训练模式导出")
    parser.add_argument("--dynamic", action="store_true", help="是否使用动态轴")
    parser.add_argument("--simplify", action="store_true", help="是否简化模型")
    return parser.parse_args()


def main(opt):
    """
    主程序入口
    """
    set_logging()
    print(colorstr("export: ") + ", ".join(f"{k}={v}" for k, v in vars(opt).items()))
    run(**vars(opt))


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)