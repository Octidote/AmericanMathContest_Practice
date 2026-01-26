# sustainable_tourism_main.py
# 可持续旅游模型 - 遗传算法优化系统

import numpy as np
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def main():
    """主控程序"""
    print("可持续旅游模型 - 遗传算法优化系统")
    print("=" * 80)

    # 全局方案选择
    selected_scheme = 1  # 默认为平衡型

    while True:
        print("\n请选择要运行的模块:")
        print("1. 遗传算法优化分析 (12个可视化图表)")
        print("2. 约束条件可视化 (6个3D约束图)")
        print("3. 选择优化方案")
        print("4. 设置遗传算法参数")
        print("5. 生成汇总Excel报表")
        print("6. 退出")

        choice = input("\n请输入选择 (1-6): ").strip()

        if choice == '1':
            run_optimization_model(selected_scheme)
        elif choice == '2':
            run_constraints_visualization()
        elif choice == '3':
            selected_scheme = select_scheme()
        elif choice == '4':
            ga_params = set_ga_parameters()
            run_optimization_model(selected_scheme, ga_params)
        elif choice == '5':
            generate_excel_report()
        elif choice == '6':
            print("\n感谢使用，再见!")
            break
        else:
            print("无效选择，请重新输入")

        input("\n按Enter键继续...")


def select_scheme():
    """选择优化方案"""
    print("\n" + "=" * 60)
    print("选择优化方案:")
    print("1. 平衡型 (当前方案)")
    print("2. 经济优先型 (增加收入权重)")
    print("3. 环保优先型 (增加排放权重，减少收入权重)")
    print("4. 基础设施压力优先型 (增加压力权重)")
    print("5. 自定义权重")

    while True:
        scheme_choice = input("\n请选择方案 (1-5): ").strip()

        if scheme_choice == '1':
            print("已选择: 平衡型方案")
            return 1
        elif scheme_choice == '2':
            print("已选择: 经济优先型方案")
            return 2
        elif scheme_choice == '3':
            print("已选择: 环保优先型方案")
            return 3
        elif scheme_choice == '4':
            print("已选择: 基础设施压力优先型方案")
            return 4
        elif scheme_choice == '5':
            return input_custom_weights()
        else:
            print("无效选择，请重新输入")


def input_custom_weights():
    """输入自定义权重"""
    print("\n请输入自定义权重 (总和应为1.0):")

    while True:
        try:
            w_revenue = float(input("收入权重 (0-1): "))
            w_emission = float(input("排放权重 (0-1): "))
            w_pressure = float(input("压力权重 (0-1): "))

            total = w_revenue + w_emission + w_pressure

            if abs(total - 1.0) > 0.01:
                print(f"权重总和为 {total:.2f}，请调整为1.0")
                continue

            print(f"\n自定义权重设置成功:")
            print(f"收入: {w_revenue:.2f}, 排放: {w_emission:.2f}, 压力: {w_pressure:.2f}")
            print("方案编号: 5 (自定义)")

            # 返回自定义方案的标识
            return 5

        except ValueError:
            print("请输入有效的数字")


def set_ga_parameters():
    """设置遗传算法参数"""
    print("\n" + "=" * 60)
    print("设置遗传算法参数:")

    params = {}

    try:
        params['pop_size'] = int(input("种群大小 (建议: 50-100): ") or 50)
        params['max_generations'] = int(input("最大迭代次数 (建议: 100-200): ") or 100)
        params['crossover_rate'] = float(input("交叉概率 (0.6-0.9): ") or 0.8)
        params['mutation_rate'] = float(input("变异概率 (0.01-0.1): ") or 0.1)
        params['elite_ratio'] = float(input("精英保留比例 (0.1-0.2): ") or 0.1)
        params['tournament_size'] = int(input("锦标赛选择大小 (建议: 3-5): ") or 3)

        print("\n遗传算法参数设置完成:")
        for key, value in params.items():
            print(f"  {key}: {value}")

        return params

    except ValueError:
        print("参数输入错误，使用默认参数")
        return None


def run_optimization_model(scheme_id=1, ga_params=None):
    """运行遗传算法优化模型"""
    print("\n" + "=" * 60)
    print(f"运行遗传算法优化模型 - 方案{scheme_id}")
    print("=" * 60)

    try:
        # 导入遗传算法优化模型
        from sustainable_tourism import run_ga_optimization
        print("遗传算法优化模型加载成功!")

        # 运行优化模型，传入方案ID和GA参数
        run_ga_optimization(scheme_id, ga_params)

    except ImportError as e:
        print(f"错误: 无法导入遗传算法优化模块")
        print(f"请确保 'sustainable_tourism.py' 文件在当前目录")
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
        from constraints_visualization import main as run_constraints
        print("约束可视化模块加载成功!")

        # 运行约束可视化
        run_constraints()

    except ImportError as e:
        print(f"错误: 无法导入约束可视化模块")
        print(f"请确保 'constraints_visualization.py' 文件在当前目录")
        print(f"错误详情: {e}")
    except Exception as e:
        print(f"运行约束可视化时出错: {e}")


def generate_excel_report():
    """生成汇总Excel报表"""
    print("\n" + "=" * 60)
    print("生成汇总Excel报表")
    print("=" * 60)

    try:
        from excel_generator import generate_comprehensive_report
        generate_comprehensive_report()
    except ImportError as e:
        print(f"错误: 无法导入Excel生成模块")
        print(f"请确保 'excel_generator.py' 文件在当前目录")
        print(f"错误详情: {e}")
    except Exception as e:
        print(f"生成Excel报表时出错: {e}")


if __name__ == "__main__":
    main()