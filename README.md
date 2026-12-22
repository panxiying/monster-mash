# Monster Mash Python

这是 [google/monster-mash](https://github.com/google/monster-mash) 的 Python 版本。原项目由 Dvorožňák 等人发表于 ACM Transactions on Graphics 39(6):214，并在 SIGGRAPH Asia 2020 展示。

用户在二维平面上画出角色部件，程序把这些区域膨胀成可变形的三维网格，再通过控制点摆姿势和录制动画。最终结果是顶点动画网格，可以导出为 OBJ 或 GLB。它不生成骨骼，也不生成蒙皮权重。

## 和原版的关系

原仓库是 C++、SDL 和 Emscripten 实现。这个版本用 Python 重写了同一条流程：

1. 把笔画变成有前后顺序的二维区域。
2. 开口笔画自动补上连接边，并缝到重叠的已有区域上。
3. 为每个区域建立正反两面网格，轮廓固定在绘图平面上。
4. 求解 Poisson 方程并做平方根整形，得到圆润截面。
5. 用 as-rigid-as-possible 变形跟随控制点，并按图层把重叠部件沿深度分开。
6. 导出当前帧 OBJ / GLB，或把录制结果导出为 OBJ 序列。

原仓库中的 `src` 代码采用 Apache License 2.0。这个 Python 版本沿用同一许可证。区域网格构建参考了原项目使用的 CTU `ir3d-utils` 流程，该部分原许可证为 MIT。

## 安装

需要 Python 3.9 或更新版本。

```bash
pip install -r requirements.txt
```

## 使用

打开编辑器：

```bash
python -m monster_mash serve
```

浏览器访问 `http://127.0.0.1:8765`。

- 左键拖动画部件。
- 「画到后面」把新部件放到已有图层后面。
- 「膨胀」生成三维模型。
- 进入动画后，单击网格添加控制点并拖动。
- 「录制」保存拖动过程，「导出 OBJ / GLB」写出当前模型。

生成内置示例角色：

```bash
python -m monster_mash demo -o examples/demo.obj --glb examples/demo.glb
```

## 测试

```bash
python -m unittest tests.test_pipeline
```

## 说明

这是可运行的 Python 重写，交互和数值细节与原 C++ 实现并不逐项相同。原版还包含纹理绘制、工程压缩包、模板图和基于 morph target 的动画 GLB。当前版本先覆盖草图、膨胀、分层变形、控制点动画和网格导出。
