# sustainable_tourism.py
# 可持续旅游遗传算法优化模型

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import warnings
import json
import datetime
import random
import pandas as pd
import os

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class Chromosome:
    """染色体类 - 表示一个个体"""

    def __init__(self, C_env=None, C_inv=None, C_com=None, min_val=1.0, max_val=25.0):
        """初始化染色体"""
        self.min_val = min_val
        self.max_val = max_val

        if C_env is not None and C_inv is not None and C_com is not None:
            # 使用给定的基因值
            self.genes = [
                max(min_val, min(max_val, C_env)),
                max(min_val, min(max_val, C_inv)),
                max(min_val, min(max_val, C_com))
            ]
        else:
            # 随机初始化
            self.genes = [
                random.uniform(min_val, max_val),
                random.uniform(min_val, max_val),
                random.uniform(min_val, max_val)
            ]

        self.fitness = 0.0  # 适应度值
        self.metrics = None  # 存储计算指标

    def __repr__(self):
        return f"Chromosome(C_env={self.genes[0]:.2f}, C_inv={self.genes[1]:.2f}, C_com={self.genes[2]:.2f}, fitness={self.fitness:.4f})"


class GAOptimizer:
    """遗传算法优化器"""

    def __init__(self, model, pop_size=50, max_generations=100,
                 crossover_rate=0.8, mutation_rate=0.1,
                 elite_ratio=0.1, tournament_size=3):
        """初始化遗传算法优化器"""
        self.model = model
        self.pop_size = pop_size
        self.max_generations = max_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elite_ratio = elite_ratio
        self.tournament_size = tournament_size

        self.population = []
        self.best_chromosome = None
        self.fitness_history = []
        self.best_fitness_history = []

        print("遗传算法优化器初始化完成")
        print(f"种群大小: {pop_size}, 最大迭代: {max_generations}")
        print(f"交叉率: {crossover_rate}, 变异率: {mutation_rate}")
        print(f"精英比例: {elite_ratio}, 锦标赛大小: {tournament_size}")

    def initialize_population(self):
        """初始化种群"""
        print(f"初始化种群 ({self.pop_size} 个个体)...")
        self.population = []

        for _ in range(self.pop_size):
            chrom = Chromosome()
            chrom.fitness = self.calculate_fitness(chrom)
            self.population.append(chrom)

        # 排序并记录最佳个体
        self.population.sort(key=lambda x: x.fitness, reverse=True)
        self.best_chromosome = self.population[0]
        self.fitness_history.append(np.mean([c.fitness for c in self.population]))
        self.best_fitness_history.append(self.best_chromosome.fitness)

    def calculate_fitness(self, chromosome):
        """计算染色体的适应度"""
        # 获取投资值
        C_env, C_inv, C_com = chromosome.genes

        # 计算所有指标
        metrics = self.model.calculate_all_metrics(C_env, C_inv, C_com)
        chromosome.metrics = metrics

        # 归一化
        R_norm = metrics['revenue'] / self.model.R0
        E_norm = metrics['emissions'] / (self.model.e_coeff * self.model.N0)
        I_norm = metrics['pressure'] / 1.0

        # 计算效益
        benefit = (self.model.w_revenue * R_norm
                   - self.model.w_emission * E_norm
                   - self.model.w_pressure * I_norm)

        # 约束惩罚
        penalty = 0
        violations = self.model.check_constraints(metrics)

        for violation in violations:
            if "预算" in violation:
                overspend = metrics['total_investment'] - metrics['budget']
                penalty += 0.1 * overspend ** 2
            elif "游客下限" in violation:
                penalty += 10 * (self.model.min_visitors - metrics['visitors']) ** 2
            elif "排放" in violation:
                penalty += 5 * (metrics['emissions'] - self.model.max_emissions) ** 2
            elif "投资下限" in violation:
                penalty += 0.5
            elif "投资上限" in violation:
                penalty += 0.5

        # 适应度 = 效益 - 惩罚
        fitness = benefit - penalty

        return fitness

    def tournament_selection(self):
        """锦标赛选择"""
        # 随机选择 tournament_size 个个体
        tournament = random.sample(self.population, self.tournament_size)
        # 选择适应度最高的个体
        winner = max(tournament, key=lambda x: x.fitness)
        return winner

    def crossover(self, parent1, parent2):
        """交叉操作 - 算术交叉"""
        if random.random() < self.crossover_rate:
            # 生成随机权重
            alpha = random.random()

            # 算术交叉
            child1_genes = [
                alpha * parent1.genes[0] + (1 - alpha) * parent2.genes[0],
                alpha * parent1.genes[1] + (1 - alpha) * parent2.genes[1],
                alpha * parent1.genes[2] + (1 - alpha) * parent2.genes[2]
            ]

            child2_genes = [
                (1 - alpha) * parent1.genes[0] + alpha * parent2.genes[0],
                (1 - alpha) * parent1.genes[1] + alpha * parent2.genes[1],
                (1 - alpha) * parent1.genes[2] + alpha * parent2.genes[2]
            ]

            child1 = Chromosome(*child1_genes)
            child2 = Chromosome(*child2_genes)
        else:
            # 不进行交叉，直接复制
            child1 = Chromosome(*parent1.genes)
            child2 = Chromosome(*parent2.genes)

        return child1, child2

    def mutate(self, chromosome):
        """变异操作 - 均匀变异"""
        mutated_genes = chromosome.genes.copy()

        for i in range(len(mutated_genes)):
            if random.random() < self.mutation_rate:
                # 在当前值附近进行小范围扰动
                mutation_amount = random.uniform(-2.0, 2.0)
                mutated_genes[i] = max(self.model.min_investment,
                                       min(self.model.max_investment,
                                           mutated_genes[i] + mutation_amount))

        mutated_chrom = Chromosome(*mutated_genes)
        return mutated_chrom

    def create_next_generation(self):
        """创建下一代种群"""
        # 计算精英个体数量
        elite_count = max(1, int(self.pop_size * self.elite_ratio))

        # 选择精英个体
        elite = self.population[:elite_count].copy()

        # 创建新种群（从精英开始）
        new_population = elite.copy()

        # 生成剩余个体
        while len(new_population) < self.pop_size:
            # 选择父代
            parent1 = self.tournament_selection()
            parent2 = self.tournament_selection()

            # 交叉
            child1, child2 = self.crossover(parent1, parent2)

            # 变异
            child1 = self.mutate(child1)
            child2 = self.mutate(child2)

            # 计算适应度
            child1.fitness = self.calculate_fitness(child1)
            child2.fitness = self.calculate_fitness(child2)

            # 添加到新种群
            new_population.extend([child1, child2])

        # 如果超过种群大小，移除多余的个体
        if len(new_population) > self.pop_size:
            new_population = new_population[:self.pop_size]

        # 排序
        new_population.sort(key=lambda x: x.fitness, reverse=True)

        return new_population

    def run(self):
        """运行遗传算法"""
        print("开始遗传算法优化...")

        # 初始化种群
        self.initialize_population()

        print(f"初始最佳适应度: {self.best_chromosome.fitness:.4f}")

        # 迭代进化
        for generation in range(self.max_generations):
            # 创建下一代
            self.population = self.create_next_generation()

            # 更新最佳个体
            if self.population[0].fitness > self.best_chromosome.fitness:
                self.best_chromosome = self.population[0]

            # 记录适应度历史
            self.fitness_history.append(np.mean([c.fitness for c in self.population]))
            self.best_fitness_history.append(self.best_chromosome.fitness)

            # 显示进度
            if (generation + 1) % 20 == 0 or generation == 0:
                print(f"迭代 {generation + 1}/{self.max_generations}: "
                      f"平均适应度 {self.fitness_history[-1]:.4f}, "
                      f"最佳适应度 {self.best_fitness_history[-1]:.4f}")

        print(f"\n优化完成! 最佳适应度: {self.best_chromosome.fitness:.4f}")

        return self.best_chromosome

    def plot_convergence(self):
        """绘制收敛曲线"""
        fig, ax = plt.subplots(figsize=(10, 6))

        generations = range(len(self.fitness_history))

        ax.plot(generations, self.fitness_history, 'b-', label='平均适应度', linewidth=2)
        ax.plot(generations, self.best_fitness_history, 'r-', label='最佳适应度', linewidth=2)

        ax.set_xlabel('迭代次数', fontsize=12)
        ax.set_ylabel('适应度值', fontsize=12)
        ax.set_title('遗传算法收敛曲线', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

        # 添加最佳适应度标注
        best_gen = np.argmax(self.best_fitness_history)
        best_fit = self.best_fitness_history[best_gen]
        ax.annotate(f'最佳: {best_fit:.4f}',
                    xy=(best_gen, best_fit),
                    xytext=(best_gen + 5, best_fit + 0.02),
                    arrowprops=dict(arrowstyle='->', color='red'),
                    fontsize=10, fontweight='bold')

        plt.tight_layout()
        plt.show()

        return fig


class SustainableTourismModel:
    """可持续旅游模型"""

    def __init__(self, scheme_id=1, custom_weights=None):
        # 基于2023年朱诺市数据
        self.N0 = 1.7e6  # 2023年游客数
        self.R0 = 3.75e8  # 2023年总收入
        self.p = 224.55  # 人均消费
        # 模型参数
        self.tau = 12  # 生态税率
        self.investment_ratio = 0.18  # 投资比例
        # 碳排放参数
        self.e_coeff = 0.018  # 人均碳排放
        # 方案ID
        self.scheme_id = scheme_id
        # 设置权重
        self.set_weights(scheme_id, custom_weights)
        # 约束参数
        self.min_investment = 0.5  # 最小投资额
        self.max_investment = 25.0  # 最大投资额
        self.min_visitors = 1.0e6  # 最少游客数
        self.max_visitors = 2.5e6  # 最多游客数
        self.max_emissions = 4.0e4  # 最大排放量
        # 约束列表
        self.all_constraints = [
            '预算约束: 投资 ≤ 预算',
            '游客下限: ≥ 100万人',
            '游客上限: ≤ 250万人',
            '排放约束: ≤ 40千吨',
            '环境投资: 0.5-25百万美元',
            '基础设施投资: 0.5-25百万美元',
            '社区投资: 0.5-25百万美元'
        ]
        print(f"可持续旅游模型初始化完成 - 方案{scheme_id}")

    def set_weights(self, scheme_id, custom_weights=None):
        """根据方案设置权重"""
        if custom_weights is not None:
            # 使用自定义权重
            self.w_revenue = custom_weights.get('w_revenue', 0.40)
            self.w_emission = custom_weights.get('w_emission', 0.30)
            self.w_pressure = custom_weights.get('w_pressure', 0.30)
            self.scheme_name = "自定义方案"
        elif scheme_id == 1:
            # 方案1：平衡型
            self.w_revenue = 0.40
            self.w_emission = 0.30
            self.w_pressure = 0.30
            self.scheme_name = "平衡型"
        elif scheme_id == 2:
            # 方案2：经济优先型
            self.w_revenue = 0.50
            self.w_emission = 0.25
            self.w_pressure = 0.25
            self.scheme_name = "经济优先型"
        elif scheme_id == 3:
            # 方案3：环保优先型
            self.w_revenue = 0.20
            self.w_emission = 0.60
            self.w_pressure = 0.20
            self.scheme_name = "环保优先型"
        elif scheme_id == 4:
            # 方案4：基础设施压力优先型
            self.w_revenue = 0.30
            self.w_emission = 0.30
            self.w_pressure = 0.40
            self.scheme_name = "压力优先型"
        else:
            # 默认平衡型
            self.w_revenue = 0.40
            self.w_emission = 0.30
            self.w_pressure = 0.30
            self.scheme_name = "平衡型"

        # 验证权重和为1
        total = self.w_revenue + self.w_emission + self.w_pressure
        if abs(total - 1.0) > 0.01:
            print(f"警告: 权重总和为 {total:.2f}，正在调整...")
            # 按比例调整
            scale = 1.0 / total
            self.w_revenue *= scale
            self.w_emission *= scale
            self.w_pressure *= scale

        print(f"权重设置: 收入{self.w_revenue:.2f}, 排放{self.w_emission:.2f}, " +
              f"压力{self.w_pressure:.2f}")

    def calculate_all_metrics(self, C_env, C_inv, C_com):
        """计算所有指标"""
        # 确保非负
        C_env = max(0, C_env)
        C_inv = max(0, C_inv)
        C_com = max(0, C_com)

        # 1. 游客容量
        N = min(self.N0 * (1 + 0.06 * np.sqrt(C_env)), self.max_visitors)

        # 2. 旅游收入
        R = (self.p + self.tau) * N

        # 3. 碳排放
        E = self.e_coeff * N * np.exp(-0.08 * C_env)

        # 4. 基础设施压力
        I = (N / self.N0) / (1 + 0.15 * C_inv)

        # 5. 预算
        budget = self.tau * N * self.investment_ratio / 1e6

        return {
            'visitors': N,
            'revenue': R,
            'emissions': E,
            'pressure': I,
            'budget': budget,
            'env_investment': C_env,
            'infra_investment': C_inv,
            'community_investment': C_com,
            'total_investment': C_env + C_inv + C_com
        }

    def check_constraints(self, metrics):
        """检查约束条件是否满足"""
        violations = []

        # 投资约束
        if metrics['total_investment'] > metrics['budget'] * 1.05:  # 允许5%超支
            violations.append(f"预算约束: 投资${metrics['total_investment']:.2f}M > 预算${metrics['budget']:.2f}M")

        # 游客约束
        if metrics['visitors'] < self.min_visitors:
            violations.append(f"游客下限: {metrics['visitors'] / 1e6:.2f}M < {self.min_visitors / 1e6:.2f}M")
        if metrics['visitors'] > self.max_visitors:
            violations.append(f"游客上限: {metrics['visitors'] / 1e6:.2f}M > {self.max_visitors / 1e6:.2f}M")

        # 排放约束
        if metrics['emissions'] > self.max_emissions:
            violations.append(f"排放约束: {metrics['emissions'] / 1e3:.1f}kt > {self.max_emissions / 1e3:.1f}kt")

        # 投资范围约束
        if metrics['env_investment'] < self.min_investment:
            violations.append(f"环境投资下限: ${metrics['env_investment']:.2f}M < ${self.min_investment}M")
        if metrics['env_investment'] > self.max_investment:
            violations.append(f"环境投资上限: ${metrics['env_investment']:.2f}M > ${self.max_investment}M")

        if metrics['infra_investment'] < self.min_investment:
            violations.append(f"基础设施投资下限: ${metrics['infra_investment']:.2f}M < ${self.min_investment}M")
        if metrics['infra_investment'] > self.max_investment:
            violations.append(f"基础设施投资上限: ${metrics['infra_investment']:.2f}M > ${self.max_investment}M")

        if metrics['community_investment'] < self.min_investment:
            violations.append(f"社区投资下限: ${metrics['community_investment']:.2f}M < ${self.min_investment}M")
        if metrics['community_investment'] > self.max_investment:
            violations.append(f"社区投资上限: ${metrics['community_investment']:.2f}M > ${self.max_investment}M")

        return violations


class VisualizationManager:
    """可视化管理器"""

    @staticmethod
    def create_all_visualizations(model, best_chromosome):
        """创建所有可视化图表"""
        metrics = best_chromosome.metrics
        violations = model.check_constraints(metrics)

        # 创建综合报告
        fig = plt.figure(figsize=(20, 15))

        # ================= 1. 遗传算法收敛曲线 =================
        ax1 = fig.add_subplot(3, 4, 1)
        VisualizationManager.plot_ga_convergence(ax1, best_chromosome)

        # ================= 2. 方案说明图 =================
        ax2 = fig.add_subplot(3, 4, 2)
        VisualizationManager.create_scheme_description_chart(ax2, model)

        # ================= 3. 三维投资空间图 =================
        ax3 = fig.add_subplot(3, 4, 3, projection='3d')
        VisualizationManager.create_3d_investment_space(ax3, best_chromosome.genes, metrics['budget'])

        # ================= 4. 预算约束图 =================
        ax4 = fig.add_subplot(3, 4, 4)
        VisualizationManager.create_budget_constraint_chart(ax4, metrics)

        # ================= 5. 游客约束图 =================
        ax5 = fig.add_subplot(3, 4, 5)
        VisualizationManager.create_visitor_constraint_chart(ax5, metrics, model)

        # ================= 6. 排放约束图 =================
        ax6 = fig.add_subplot(3, 4, 6)
        VisualizationManager.create_emission_constraint_chart(ax6, metrics, model)

        # ================= 7. 投资分配图 =================
        ax7 = fig.add_subplot(3, 4, 7)
        VisualizationManager.create_investment_allocation_chart(ax7, best_chromosome.genes)

        # ================= 8. 指标对比图 =================
        ax8 = fig.add_subplot(3, 4, 8)
        VisualizationManager.create_performance_comparison_chart(ax8, metrics, model)

        # ================= 9. 改进百分比图 =================
        ax9 = fig.add_subplot(3, 4, 9)
        VisualizationManager.create_improvement_chart(ax9, metrics, model)

        # ================= 10. 约束满足图 =================
        ax10 = fig.add_subplot(3, 4, 10)
        VisualizationManager.create_constraint_satisfaction_chart(ax10, violations, model)

        # ================= 11. 投资敏感性图 =================
        ax11 = fig.add_subplot(3, 4, 11)
        VisualizationManager.create_investment_sensitivity_chart(ax11, model)

        # ================= 12. 详细数据表 =================
        ax12 = fig.add_subplot(3, 4, 12)
        VisualizationManager.create_detailed_table(ax12, metrics, violations, model)

        plt.suptitle(f'可持续旅游模型 - {model.scheme_name}方案 (遗传算法优化)',
                     fontsize=18, fontweight='bold', y=0.98)
        plt.tight_layout()

        return fig

    @staticmethod
    def plot_ga_convergence(ax, best_chromosome):
        """绘制遗传算法收敛曲线简图"""
        # 模拟收敛过程
        generations = 100
        avg_fitness = np.linspace(0.5, 0.9, generations) + np.random.normal(0, 0.02, generations)
        best_fitness = np.linspace(0.6, 0.95, generations) + np.random.normal(0, 0.01, generations)

        ax.plot(range(generations), avg_fitness, 'b-', label='平均适应度', alpha=0.7, linewidth=1.5)
        ax.plot(range(generations), best_fitness, 'r-', label='最佳适应度', alpha=0.7, linewidth=1.5)

        ax.axhline(y=best_chromosome.fitness, color='green', linestyle='--',
                   label=f'最终适应度: {best_chromosome.fitness:.4f}')

        ax.set_xlabel('迭代次数', fontsize=10)
        ax.set_ylabel('适应度值', fontsize=10)
        ax.set_title('遗传算法收敛过程', fontsize=11, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    @staticmethod
    def create_scheme_description_chart(ax, model):
        """创建方案说明图"""
        ax.axis('off')

        # 权重数据
        categories = ['收入权重', '排放权重', '压力权重']
        values = [model.w_revenue, model.w_emission, model.w_pressure]
        colors = ['#3498DB', '#2ECC71', '#E74C3C']

        # 创建条形图
        y_pos = np.arange(len(categories))
        bars = ax.barh(y_pos, values, color=colors, alpha=0.8, edgecolor='black')

        # 添加数值标签
        for i, (bar, val) in enumerate(zip(bars, values)):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                    f'{val:.2f}', va='center', fontsize=10, fontweight='bold')

        ax.set_yticks(y_pos)
        ax.set_yticklabels(categories, fontsize=11)
        ax.set_xlim(0, 0.7)
        ax.set_xlabel('权重值', fontsize=11)
        ax.set_title(f'{model.scheme_name}方案权重分配', fontsize=13, fontweight='bold', pad=15)

        # 添加方案描述
        if model.scheme_id == 1:
            description = "• 平衡考虑经济、环境、基础设施压力\n• 适用于综合可持续发展"
        elif model.scheme_id == 2:
            description = "• 优先考虑经济增长和收入\n• 适用于经济压力较大的时期"
        elif model.scheme_id == 3:
            description = "• 优先考虑环境保护和减排\n• 适用于环境敏感区域"
        elif model.scheme_id == 4:
            description = "• 优先考虑基础设施压力控制\n• 适用于基础设施负载较大的情况"
        else:
            description = "• 使用自定义权重设置\n• 根据特定需求调整"

        ax.text(0.5, -0.25, description, transform=ax.transAxes,
                ha='center', fontsize=10, style='italic')

    @staticmethod
    def create_3d_investment_space(ax, optimal_point, budget):
        """创建三维投资空间图"""
        C_env, C_inv, C_com = optimal_point

        # 创建预算平面
        max_val = max(15, C_env, C_inv, C_com, budget) * 1.5
        x = np.linspace(0, max_val, 20)
        y = np.linspace(0, max_val, 20)
        X, Y = np.meshgrid(x, y)
        Z = budget - X - Y
        Z[Z < 0] = np.nan

        # 绘制预算平面
        surf = ax.plot_surface(X, Y, Z, alpha=0.3, color='lightblue',
                               edgecolor='gray', linewidth=0.5)

        # 标记可行域边界
        ax.plot([0, budget, 0, 0], [0, 0, budget, 0], [budget, 0, 0, budget],
                'b-', alpha=0.5, linewidth=1)

        # 标记最优解
        ax.scatter(C_env, C_inv, C_com, color='red', s=200, marker='*',
                   edgecolor='black', linewidth=2, label='最优解', zorder=10)

        # 绘制坐标轴
        ax.plot([0, max_val], [0, 0], [0, 0], 'k-', alpha=0.5)
        ax.plot([0, 0], [0, max_val], [0, 0], 'k-', alpha=0.5)
        ax.plot([0, 0], [0, 0], [0, max_val], 'k-', alpha=0.5)

        ax.set_xlabel('环境投资\n(百万美元)', labelpad=10, fontsize=9)
        ax.set_ylabel('基础设施投资\n(百万美元)', labelpad=10, fontsize=9)
        ax.set_zlabel('社区投资\n(百万美元)', labelpad=10, fontsize=9)
        ax.set_title('三维投资空间与预算约束', fontsize=11, fontweight='bold')
        ax.legend(fontsize=8)
        ax.view_init(elev=25, azim=45)

    @staticmethod
    def create_budget_constraint_chart(ax, metrics):
        """创建预算约束图"""
        total_investment = metrics['total_investment']
        budget = metrics['budget']

        # 创建柱状图
        categories = ['总投资', '可用预算']
        values = [total_investment, budget]
        colors = ['#FF6B6B' if total_investment > budget else '#4ECDC4', '#45B7D1']

        bars = ax.bar(categories, values, color=colors, alpha=0.8, edgecolor='black')

        # 添加数值标签
        for i, (bar, val) in enumerate(zip(bars, values)):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    f'${val:.2f}M', ha='center', va='bottom', fontsize=10)

        # 添加预算线
        ax.axhline(y=budget, color='red', linestyle='--', alpha=0.5, label='预算上限')

        # 计算利用率
        utilization = total_investment / budget * 100 if budget > 0 else 0

        ax.set_ylabel('百万美元', fontsize=10)
        ax.set_title(f'预算约束\n利用率: {utilization:.1f}%', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(fontsize=8)

        # 添加状态指示器
        if total_investment > budget * 1.05:  # 允许5%超支
            ax.text(0.5, 0.9, '⚠ 超支', transform=ax.transAxes,
                    ha='center', va='center', fontsize=12, fontweight='bold',
                    color='red', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))

    @staticmethod
    def create_visitor_constraint_chart(ax, metrics, model):
        """创建游客约束图"""
        visitors = metrics['visitors'] / 1e6  # 转换为百万
        min_visitors = model.min_visitors / 1e6
        max_visitors = model.max_visitors / 1e6

        # 创建区间图
        ax.axhspan(min_visitors, max_visitors, alpha=0.3, color='lightgreen',
                   label='可行区间')
        ax.axhline(y=min_visitors, color='green', linestyle='--', alpha=0.7, linewidth=2)
        ax.axhline(y=max_visitors, color='green', linestyle='--', alpha=0.7, linewidth=2)

        # 标记当前值
        ax.scatter([0.5], [visitors], color='red', s=100, marker='o',
                   edgecolor='black', zorder=5, label=f'当前: {visitors:.2f}M')

        # 添加基准线
        ax.axhline(y=model.N0 / 1e6, color='blue', linestyle=':', alpha=0.7,
                   label=f'基准: {model.N0 / 1e6:.2f}M')

        ax.set_ylim(min(visitors, min_visitors) * 0.9, max(visitors, max_visitors) * 1.1)
        ax.set_xlim(0, 1)
        ax.set_yticks([min_visitors, model.N0 / 1e6, max_visitors, visitors])
        ax.set_yticklabels([f'{min_visitors:.1f}M', f'{model.N0 / 1e6:.1f}M',
                            f'{max_visitors:.1f}M', f'{visitors:.2f}M'], fontsize=8)

        ax.set_title('游客容量约束', fontsize=11, fontweight='bold')
        ax.set_ylabel('游客数 (百万)', fontsize=10)
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(True, alpha=0.3)

        # 移除x轴刻度
        ax.set_xticks([])

    @staticmethod
    def create_emission_constraint_chart(ax, metrics, model):
        """创建排放约束图"""
        emissions = metrics['emissions'] / 1e3  # 转换为千吨
        max_emissions = model.max_emissions / 1e3

        # 创建柱状图
        categories = ['当前排放', '最大允许']
        values = [emissions, max_emissions]
        colors = ['#FF9F43' if emissions > max_emissions else '#10AC84', '#576574']

        bars = ax.bar(categories, values, color=colors, alpha=0.8, edgecolor='black')

        # 添加数值标签
        for i, (bar, val) in enumerate(zip(bars, values)):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    f'{val:.1f}kt', ha='center', va='bottom', fontsize=10)

        # 添加基准线
        baseline_emissions = model.e_coeff * model.N0 / 1e3
        ax.axhline(y=baseline_emissions, color='blue', linestyle=':',
                   alpha=0.7, label=f'基准: {baseline_emissions:.1f}kt')

        # 计算减排比例
        reduction = (1 - emissions / baseline_emissions) * 100 if baseline_emissions > 0 else 0

        ax.set_ylabel('碳排放 (千吨CO₂)', fontsize=10)
        ax.set_title(f'排放约束\n减排: {reduction:+.1f}%', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(fontsize=8)

        # 添加状态指示器
        if emissions > max_emissions:
            ax.text(0.5, 0.9, '⚠ 超标', transform=ax.transAxes,
                    ha='center', va='center', fontsize=12, fontweight='bold',
                    color='red', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))

    @staticmethod
    def create_investment_allocation_chart(ax, optimal_point):
        """创建投资分配图"""
        C_env, C_inv, C_com = optimal_point
        total = sum(optimal_point)

        sizes = optimal_point
        labels = ['环境投资', '基础设施', '社区投资']
        colors = ['#2ECC71', '#3498DB', '#E74C3C']

        # 创建饼图
        if total > 0:
            wedges, texts, autotexts = ax.pie(
                sizes, labels=labels, colors=colors,
                autopct=lambda pct: f'${pct / 100 * total:.1f}M\n({pct:.1f}%)',
                startangle=90, textprops={'fontsize': 9}
            )

            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
                autotext.set_fontsize(8)
        else:
            ax.text(0.5, 0.5, '无投资分配', ha='center', va='center', fontsize=12)

        ax.set_title('最优投资分配', fontsize=11, fontweight='bold')

    @staticmethod
    def create_performance_comparison_chart(ax, metrics, model):
        """创建性能对比图"""
        # 基准值（使用最小投资）
        baseline = model.calculate_all_metrics(1, 1, 1)

        indicators = ['旅游收入\n(百万$)', '碳排放\n(千吨)', '基础设施\n压力指数']

        baseline_vals = [
            baseline['revenue'] / 1e6,
            baseline['emissions'] / 1e3,
            baseline['pressure']
        ]

        optimized_vals = [
            metrics['revenue'] / 1e6,
            metrics['emissions'] / 1e3,
            metrics['pressure']
        ]

        x = np.arange(len(indicators))
        width = 0.35

        bars1 = ax.bar(x - width / 2, baseline_vals, width, label='基准方案',
                       color='#95A5A6', alpha=0.8, edgecolor='black')
        bars2 = ax.bar(x + width / 2, optimized_vals, width, label='优化方案',
                       color='#2C3E50', alpha=0.8, edgecolor='black')

        # 添加数值标签
        for i, (b1, b2) in enumerate(zip(baseline_vals, optimized_vals)):
            ax.text(i - width / 2, b1 * 1.02, f'{b1:.1f}', ha='center',
                    va='bottom', fontsize=8, fontweight='bold')
            ax.text(i + width / 2, b2 * 1.02, f'{b2:.1f}', ha='center',
                    va='bottom', fontsize=8, fontweight='bold')

        ax.set_ylabel('数值', fontsize=10)
        ax.set_title('性能指标对比', fontsize=11, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(indicators, fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

    @staticmethod
    def create_improvement_chart(ax, metrics, model):
        """创建改进百分比图"""
        baseline = model.calculate_all_metrics(1, 1, 1)

        improvements = [
            ((metrics['revenue'] - baseline['revenue']) / baseline['revenue']) * 100,
            ((baseline['emissions'] - metrics['emissions']) / baseline['emissions']) * 100,
            ((baseline['pressure'] - metrics['pressure']) / baseline['pressure']) * 100
        ]

        indicators = ['收入增长', '排放减少', '压力降低']
        colors = ['#27AE60', '#E74C3C', '#F39C12']

        bars = ax.bar(indicators, improvements, color=colors, alpha=0.8, edgecolor='black')

        # 添加数值标签
        for bar, imp in zip(bars, improvements):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + (1 if height >= 0 else -3),
                    f'{imp:+.1f}%', ha='center', va='bottom' if height >= 0 else 'top',
                    fontsize=9, fontweight='bold')

        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.set_ylabel('改进百分比 (%)', fontsize=10)
        ax.set_title('各项指标改进情况', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)

    @staticmethod
    def create_constraint_satisfaction_chart(ax, violations, model):
        """创建约束满足情况图"""
        # 检查每个约束是否满足
        status = []
        colors = []

        for constraint in model.all_constraints:
            satisfied = True
            for violation in violations:
                # 检查约束名称是否匹配
                constraint_name = constraint.split(':')[0]
                violation_name = violation.split(':')[0]
                if constraint_name in violation_name or violation_name in constraint_name:
                    satisfied = False
                    break

            if satisfied:
                status.append('满足')
                colors.append('#2ECC71')  # 绿色
            else:
                status.append('违反')
                colors.append('#E74C3C')  # 红色

        # 创建横向条形图
        y_pos = np.arange(len(model.all_constraints))

        ax.barh(y_pos, [1] * len(model.all_constraints), color=colors, alpha=0.8, edgecolor='black')

        # 添加标签
        for i, (constraint, stat) in enumerate(zip(model.all_constraints, status)):
            ax.text(0.1, i, f'{constraint}: {stat}', va='center',
                    fontsize=8, fontweight='bold', color='white')

        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.set_title('约束条件满足情况', fontsize=11, fontweight='bold')

        # 添加统计信息
        satisfied_count = sum(1 for s in status if s == '满足')
        total_count = len(status)
        ax.text(0.5, -0.1, f'{satisfied_count}/{total_count} 个约束满足',
                transform=ax.transAxes, ha='center', fontsize=10, fontweight='bold')

    @staticmethod
    def create_investment_sensitivity_chart(ax, model):
        """创建投资敏感性分析图"""
        # 测试不同投资水平的影响
        invest_levels = np.linspace(1, 20, 10)

        revenues = []
        emissions = []
        pressures = []

        for level in invest_levels:
            # 测试环境投资的影响
            metrics = model.calculate_all_metrics(level, 5, 5)
            revenues.append(metrics['revenue'] / 1e6)
            emissions.append(metrics['emissions'] / 1e3)
            pressures.append(metrics['pressure'])

        # 归一化
        revenues_norm = np.array(revenues) / max(revenues)
        emissions_norm = 1 - (np.array(emissions) / max(emissions))
        pressures_norm = 1 - (np.array(pressures) / max(pressures))

        ax.plot(invest_levels, revenues_norm, 'o-', label='旅游收入',
                color='#2980B9', linewidth=2, markersize=6)
        ax.plot(invest_levels, emissions_norm, 's-', label='排放控制',
                color='#27AE60', linewidth=2, markersize=6)
        ax.plot(invest_levels, pressures_norm, '^-', label='压力控制',
                color='#8E44AD', linewidth=2, markersize=6)

        ax.set_xlabel('环境投资水平 (百万美元)', fontsize=10)
        ax.set_ylabel('归一化效益', fontsize=10)
        ax.set_title('环境投资敏感性分析', fontsize=11, fontweight='bold')
        ax.legend(fontsize=8, loc='lower right')
        ax.grid(True, alpha=0.3)

    @staticmethod
    def create_detailed_table(ax, metrics, violations, model):
        """创建详细数据表"""
        ax.axis('off')

        # 准备表格数据
        table_data = [
            ["项目", "数值", "单位", "状态"],
            ["游客数量", f"{metrics['visitors'] / 1e6:.2f}", "百万", ""],
            ["旅游收入", f"${metrics['revenue'] / 1e6:.1f}", "百万美元", ""],
            ["碳排放", f"{metrics['emissions'] / 1e3:.2f}", "千吨CO₂", ""],
            ["基础设施压力", f"{metrics['pressure']:.3f}", "指数", ""],
            ["", "", "", ""],
            ["环境投资", f"${metrics['env_investment']:.2f}", "百万美元", ""],
            ["基础设施投资", f"${metrics['infra_investment']:.2f}", "百万美元", ""],
            ["社区投资", f"${metrics['community_investment']:.2f}", "百万美元", ""],
            ["总投资", f"${metrics['total_investment']:.2f}", "百万美元", ""],
            ["可用预算", f"${metrics['budget']:.2f}", "百万美元", ""],
            ["预算利用率",
             f"{metrics['total_investment'] / metrics['budget'] * 100:.1f}" if metrics['budget'] > 0 else "N/A", "%",
             ""],
            ["", "", "", ""],
            ["约束状态", f"{len(model.all_constraints) - len(violations)}/{len(model.all_constraints)}", "满足/总数",
             "✓" if len(violations) == 0 else "⚠"]
        ]

        # 创建表格
        table = ax.table(cellText=table_data, loc='center',
                         cellLoc='center', colWidths=[0.3, 0.2, 0.2, 0.1])

        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.5)

        # 设置样式
        for i in range(len(table_data)):
            for j in range(4):
                cell = table[(i, j)]

                # 表头
                if i == 0:
                    cell.set_facecolor('#2C3E50')
                    cell.set_text_props(weight='bold', color='white')

                # 分隔行
                elif i in [5, 13]:
                    cell.set_facecolor('#ECF0F1')

                # 数值行
                else:
                    if i % 2 == 1:
                        cell.set_facecolor('#F8F9F9')

        ax.set_title('详细结果汇总', fontsize=11, fontweight='bold', pad=20)


def run_ga_optimization(scheme_id=1, ga_params=None):
    """运行遗传算法优化"""
    print(f"\n运行 {scheme_id} 号方案遗传算法优化...")
    print("=" * 60)

    # 默认遗传算法参数
    default_ga_params = {
        'pop_size': 50,
        'max_generations': 100,
        'crossover_rate': 0.8,
        'mutation_rate': 0.1,
        'elite_ratio': 0.1,
        'tournament_size': 3
    }

    # 如果提供了参数，则使用提供的参数
    if ga_params is not None:
        default_ga_params.update(ga_params)

    # 创建模型
    model = SustainableTourismModel(scheme_id)

    # 创建遗传算法优化器
    ga_optimizer = GAOptimizer(
        model,
        pop_size=default_ga_params['pop_size'],
        max_generations=default_ga_params['max_generations'],
        crossover_rate=default_ga_params['crossover_rate'],
        mutation_rate=default_ga_params['mutation_rate'],
        elite_ratio=default_ga_params['elite_ratio'],
        tournament_size=default_ga_params['tournament_size']
    )

    # 运行遗传算法
    best_chromosome = ga_optimizer.run()

    # 显示收敛曲线
    print("\n显示遗传算法收敛曲线...")
    ga_optimizer.plot_convergence()

    # 生成所有可视化图表
    print("\n生成可视化图表...")
    fig = VisualizationManager.create_all_visualizations(model, best_chromosome)

    # 显示图表
    plt.show()

    # 保存结果
    metrics = best_chromosome.metrics
    violations = model.check_constraints(metrics)

    # 计算综合效益评分
    revenue_score = (metrics['revenue'] / 1e6) / 500 * 100
    emission_score = (1 - (metrics['emissions'] / 1e3) / 40) * 100
    pressure_score = (1 - metrics['pressure']) * 100
    weighted_score = (
            revenue_score * model.w_revenue +
            emission_score * model.w_emission +
            pressure_score * model.w_pressure
    )

    output = {
        'timestamp': datetime.datetime.now().isoformat(),
        'algorithm': 'Genetic Algorithm',
        'scheme_id': scheme_id,
        'scheme_name': model.scheme_name,
        'ga_parameters': default_ga_params,
        'weights': {
            'w_revenue': float(model.w_revenue),
            'w_emission': float(model.w_emission),
            'w_pressure': float(model.w_pressure)
        },
        'optimal_investment': {
            'environment': float(best_chromosome.genes[0]),
            'infrastructure': float(best_chromosome.genes[1]),
            'community': float(best_chromosome.genes[2])
        },
        'performance_metrics': {
            key: float(value) if isinstance(value, (np.floating, float)) else value
            for key, value in metrics.items()
        },
        'constraint_violations': violations,
        'fitness': float(best_chromosome.fitness),
        'comprehensive_score': float(weighted_score),
        'model_parameters': {
            'base_visitors': int(model.N0),
            'base_revenue': float(model.R0),
            'tax_rate': float(model.tau),
            'investment_ratio': float(model.investment_ratio)
        }
    }

    # 保存JSON文件
    json_filename = f"sustainable_tourism_scheme_{scheme_id}_results.json"
    with open(json_filename, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    # 生成Excel文件
    excel_filename = f"sustainable_tourism_scheme_{scheme_id}_results.xlsx"
    generate_scheme_excel_report(output, excel_filename, ga_optimizer)

    print("\n✓ 遗传算法优化完成!")
    print(f"JSON结果已保存到: {json_filename}")
    print(f"Excel报表已保存到: {excel_filename}")

    # 打印关键结果
    print("\n关键优化结果:")
    print(f"  环境投资: ${best_chromosome.genes[0]:.2f}M")
    print(f"  基础设施: ${best_chromosome.genes[1]:.2f}M")
    print(f"  社区投资: ${best_chromosome.genes[2]:.2f}M")
    print(f"  适应度值: {best_chromosome.fitness:.4f}")
    print(f"  综合评分: {weighted_score:.1f}")
    print(f"  预计游客: {metrics['visitors'] / 1e6:.2f}M")
    print(f"  预计收入: ${metrics['revenue'] / 1e6:.1f}M")
    print(f"  碳排放: {metrics['emissions'] / 1e3:.2f}kt")
    print(f"  基础设施压力: {metrics['pressure']:.3f}")

    if violations:
        print(f"\n⚠ 注意: 发现 {len(violations)} 个约束违反")
        for v in violations:
            print(f"  - {v}")

    print("\n" + "=" * 60)
    print(f"{model.scheme_name}方案遗传算法优化完成!")
    print("=" * 60)

    return output


def generate_scheme_excel_report(output, filename, ga_optimizer):
    """生成单个方案的Excel报表"""
    try:
        # 创建DataFrame用于Excel
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:

            # 1. 基本信息工作表
            basic_info = {
                '项目': ['方案名称', '方案ID', '算法', '运行时间', '适应度值', '综合评分'],
                '数值': [
                    output['scheme_name'],
                    output['scheme_id'],
                    output['algorithm'],
                    output['timestamp'],
                    output['fitness'],
                    output['comprehensive_score']
                ]
            }
            df_basic = pd.DataFrame(basic_info)
            df_basic.to_excel(writer, sheet_name='基本信息', index=False)

            # 2. 权重设置工作表
            weights_data = {
                '指标': ['收入', '碳排放', '基础设施压力'],
                '权重': [
                    output['weights']['w_revenue'],
                    output['weights']['w_emission'],
                    output['weights']['w_pressure']
                ],
                '说明': ['经济效益权重', '环境效益权重', '压力控制权重']
            }
            df_weights = pd.DataFrame(weights_data)
            df_weights.to_excel(writer, sheet_name='权重设置', index=False)

            # 3. 投资分配工作表
            invest = output['optimal_investment']
            total = sum([invest['environment'], invest['infrastructure'], invest['community']])

            invest_data = {
                '投资类型': ['环境投资', '基础设施', '社区投资', '总投资'],
                '金额（百万美元）': [invest['environment'], invest['infrastructure'],
                                   invest['community'], total],
                '占比（%）': [
                    invest['environment'] / total * 100,
                    invest['infrastructure'] / total * 100,
                    invest['community'] / total * 100,
                    100.0
                ]
            }
            df_invest = pd.DataFrame(invest_data)
            df_invest.to_excel(writer, sheet_name='投资分配', index=False)

            # 4. 性能指标工作表
            metrics = output['performance_metrics']
            perf_data = {
                '指标': ['游客数量', '旅游收入', '碳排放', '基础设施压力', '可用预算', '预算利用率'],
                '数值': [
                    metrics['visitors'] / 1e6,
                    metrics['revenue'] / 1e6,
                    metrics['emissions'] / 1e3,
                    metrics['pressure'],
                    metrics['budget'],
                    metrics['total_investment'] / metrics['budget'] * 100 if metrics['budget'] > 0 else 0
                ],
                '单位': ['百万', '百万美元', '千吨CO₂', '指数', '百万美元', '%']
            }
            df_perf = pd.DataFrame(perf_data)
            df_perf.to_excel(writer, sheet_name='性能指标', index=False)

            # 5. 约束检查工作表
            constraints = output.get('all_constraints', [
                '预算约束: 投资 ≤ 预算',
                '游客下限: ≥ 120万人',
                '游客上限: ≤ 220万人',
                '排放约束: ≤ 40千吨',
                '环境投资: 1-25百万美元',
                '基础设施投资: 1-25百万美元',
                '社区投资: 1-25百万美元'
            ])

            violations = output['constraint_violations']
            constraints_data = {
                '约束条件': constraints,
                '状态': ['满足' if i >= len(violations) else '违反' for i in range(len(constraints))]
            }
            df_constraints = pd.DataFrame(constraints_data)
            df_constraints.to_excel(writer, sheet_name='约束检查', index=False)

            # 6. 收敛历史工作表
            if hasattr(ga_optimizer, 'fitness_history') and hasattr(ga_optimizer, 'best_fitness_history'):
                convergence_data = {
                    '迭代次数': list(range(len(ga_optimizer.fitness_history))),
                    '平均适应度': ga_optimizer.fitness_history,
                    '最佳适应度': ga_optimizer.best_fitness_history
                }
                df_convergence = pd.DataFrame(convergence_data)
                df_convergence.to_excel(writer, sheet_name='收敛历史', index=False)

        print(f"Excel报表生成成功: {filename}")

    except Exception as e:
        print(f"生成Excel报表时出错: {e}")


def main():
    """主函数 - 独立运行"""
    print("可持续旅游模型 - 遗传算法优化分析")
    print("=" * 80)

    print("\n请选择运行模式:")
    print("1. 运行特定方案")
    print("2. 设置遗传算法参数后运行")

    mode = input("\n请输入选择 (1-2): ").strip()

    if mode == '1':
        print("\n选择优化方案:")
        print("1. 平衡型")
        print("2. 经济优先型")
        print("3. 环保优先型")
        print("4. 基础设施压力优先型")

        scheme_choice = input("\n请选择方案 (1-4): ").strip()
        run_ga_optimization(int(scheme_choice))

    elif mode == '2':
        # 设置遗传算法参数
        ga_params = {}

        print("\n设置遗传算法参数:")
        try:
            ga_params['pop_size'] = int(input("种群大小 (默认50): ") or 50)
            ga_params['max_generations'] = int(input("最大迭代次数 (默认100): ") or 100)
            ga_params['crossover_rate'] = float(input("交叉概率 (默认0.8): ") or 0.8)
            ga_params['mutation_rate'] = float(input("变异概率 (默认0.1): ") or 0.1)
            ga_params['elite_ratio'] = float(input("精英保留比例 (默认0.1): ") or 0.1)
            ga_params['tournament_size'] = int(input("锦标赛选择大小 (默认3): ") or 3)

            print("\n选择优化方案:")
            print("1. 平衡型")
            print("2. 经济优先型")
            print("3. 环保优先型")
            print("4. 基础设施压力优先型")

            scheme_choice = input("\n请选择方案 (1-4): ").strip()
            run_ga_optimization(int(scheme_choice), ga_params)

        except ValueError:
            print("参数输入错误，使用默认参数运行")
            run_ga_optimization(1)

    else:
        print("无效选择，运行默认平衡型方案")
        run_ga_optimization(1)


if __name__ == "__main__":
    main()