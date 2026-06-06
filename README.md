# PhysicsProject

这是一个基于 Python 的广义相对论热循环可视化项目。

项目使用一个简化的卡诺热机模型，研究在 Schwarzschild 引力场中，不同半径处热源与冷源的引力红移如何影响局部观测量与远处观测量。

## 项目内容

- `src/app.py`：交互式可视化主程序
- `src/physics.py`：物理模型与热循环计算
- `src/report_plots.py`：自动生成状态曲线与结果图
- `src/generate_figures.py`：批量导出示例图片和数据
- `assets/`：示例输出图像与数据文件

## 环境要求

- Python 3.10+

## 安装依赖

```bash
pip install -r requirements.txt
```

## 启动程序

```bash
python src/app.py
```

## 导出示例图

```bash
python src/generate_figures.py
```

## 说明

- 本公开目录仅包含程序代码、运行依赖和示例输出资源。
- 与课程报告、校徽图片、PDF 文档及个人信息相关的内容已排除在外。
