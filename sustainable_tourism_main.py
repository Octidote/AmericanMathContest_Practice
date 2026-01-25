# sustainable_tourism_main.py

import numpy as np
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def main():
    """主控程序"""
    print("可持续旅游模型 - 完整分析系统")
    print("=" * 80)

    while True:
        print("\n请选择要运行的模块:")
        print("1. 完整优化模型 (12个可视化图表)")
        print("2. 约束条件可视化 (6个3D约束图)")
        print("3. 运行所有模块")
        print("4. 退出")

        choice = input("\n请输入选择 (1-4): ").strip()

        if choice == '1':
            run_optimization_model()
        elif choice == '2':
            run_constraints_visualization()
        elif choice == '3':
            run_all_modules()
        elif choice == '4':
            print("\n感谢使用，再见!")
            break
        else:
            print("无效选择，请重新输入")

        input("\n按Enter键继续...")


def run_optimization_model():
    """运行优化模型"""
    print("\n" + "=" * 60)
    print("运行可持续旅游优化模型...")
    print("=" * 60)

    try:
        # 导入优化模型
        from sustainable_tourism_complete import SustainableTourismVisualizer, main as run_optimizer
        print("优化模型加载成功!")

        # 运行优化模型
        run_optimizer()

    except ImportError as e:
        print(f"错误: 无法导入优化模型模块")
        print(f"请确保 'sustainable_tourism_complete_fixed.py' 文件在当前目录")
        print(f"错误详情: {e}")
    except Exception as e:
        print(f"运行优化模型时出错: {e}")


def run_constraints_visualization():
    """运行约束条件可视化"""
    print("\n" + "=" * 60)
    print("运行约束条件可视化...")
    print("=" * 60)

    try:
        # 导入约束可视化
        from constraints_visualization import ConstraintsVisualizer, main as run_constraints
        print("约束可视化模块加载成功!")

        # 运行约束可视化
        run_constraints()

    except ImportError as e:
        print(f"错误: 无法导入约束可视化模块")
        print(f"请确保 'constraints_visualization.py' 文件在当前目录")
        print(f"错误详情: {e}")
    except Exception as e:
        print(f"运行约束可视化时出错: {e}")


def run_all_modules():
    """运行所有模块"""
    print("\n" + "=" * 60)
    print("运行所有分析模块...")
    print("=" * 60)

    run_optimization_model()

    print("\n" + "=" * 60)
    print("优化模型完成，开始约束可视化...")
    print("=" * 60)

    run_constraints_visualization()

    print("\n" + "=" * 60)
    print("所有模块运行完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()